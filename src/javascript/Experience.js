import { Scene } from 'three'
import Configs from './Configs'
import Sizes from './Utils/Sizes'
import { NIFTILoader } from './Utils/NIFTILoader'
import Camera from './Camera'
import Renderer from './Renderer'
import World from './World/World'
import Computes from './Computes/Computes'
import GUI from './GUI'
import sources from './sources'

const settleTime = 180
const fpsInterval = 500

// Allow the progress state to paint before synchronous GPU preparation.
const afterPaint = () => new Promise(resolve => requestAnimationFrame(() => setTimeout(resolve)))

export default class Experience
{
    static instance = null

    constructor(canvas, context)
    {
        if (Experience.instance) return Experience.instance
        Experience.instance = this
        window.experience = this

        this.canvas = canvas
        this.context = context
        this.scene = new Scene()
        this.configs = new Configs()
        this.sizes = new Sizes(canvas)
        this.camera = new Camera()
        this.renderer = new Renderer()
        this.computes = new Computes()
        this.world = new World()
        this.loader = new NIFTILoader()
        this.motionQuality = true
        this.measureFPS = false
        this.gui = new GUI(this)

        this.sizes.on('resize', () => {
            this.camera.resize()
            this.renderer.resize()
            this.invalidate()
        })
        this.configs.on('change', event => {
            if (this.scan) this.world.change(event)
            this.invalidate()
        })
        this.camera.on('change', () => {
            this.motionUntil = 0
            this.invalidate()
        })
        this.camera.controls.addEventListener('change', () => {
            this.motionUntil = performance.now() + settleTime
            this.invalidate()
        })
    }

    loadDemo(id)
    {
        const source = sources[id]
        if (!source || this.loading || this.scan?.id === id) return
        return this.loadScan({ ...source, id, title: 'Head & neck' }, progress =>
            this.loader.loadBuffer(source.path, progress))
    }

    loadLocal(file)
    {
        if (this.loading) return
        return this.loadScan({ title: file.name, local: true, scale: 1 }, () => {
            if (!/\.nii(\.gz)?$/i.test(file.name)) throw new Error('Choose a .nii or .nii.gz file.')
            return file.arrayBuffer()
        })
    }

    async loadScan(scan, read)
    {
        this.loading = true
        const gui = this.gui
        const label = scan.label ? `${scan.title} · ${scan.label}` : scan.title
        const loadStatus = title => gui.showLoading(title, label)
        let prepared
        try
        {
            loadStatus(scan.local ? 'Reading local file' : 'Downloading CTA')
            const data = await read(event => {
                if (event.lengthComputable && event.total > 0) gui.updateLoadProgress(event.loaded / event.total)
            })
            loadStatus('Decoding NIfTI')
            await afterPaint()
            const volume = this.loader.parse(data)
            const textureLimit = this.context.getParameter(this.context.MAX_3D_TEXTURE_SIZE)
            if (volume.dimensions.some(size => size > textureLimit))
                throw new Error(`This device supports up to ${textureLimit} voxels per texture axis.`)

            const scale = scan.scale ?? (this.configs.downscaleEnabled ? this.configs.downscaleFactor : 1)
            prepared = await this.computes.prepare(volume, scale, scan.local, async stage => {
                loadStatus(stage)
                await afterPaint()
            }, fraction => this.showBuildProgress(fraction))
            loadStatus('Uploading textures')
            await afterPaint()
            const textures = [prepared.volumeMap.texture]
            if (prepared.distanceMap) textures.push(prepared.distanceMap.texture)
            this.renderer.upload(textures)

            const oldMaps = this.computes.current
            this.computes.current = prepared
            prepared = null
            this.scan = scan
            this.motionUntil = 0
            this.world.start()
            gui.showScan(scan, this.computes.volumeMap)
            this.invalidate()
            this.computes.dispose(oldMaps)
            gui.finishLoading()
        }
        catch (error)
        {
            this.computes.dispose(prepared)
            gui.finishLoading(error)
            if (this.scan?.id) gui.elements['scan-detail'].value = this.scan.id
            console.warn('Scan load failed', error)
        }
        finally
        {
            this.loading = false
            gui.syncAcceleration()
        }
    }

    setSkipping(enabled)
    {
        if (!this.scan || this.loading) return

        if (enabled && !this.computes.distanceMap?.matches(this.configs))
            return this.rebuildAcceleration(this.configs)

        this.configs.set('skippingEnabled', enabled)
        this.gui.syncAcceleration()
    }

    applyAccelerationSettings(blockSize, shadowMapMethod)
    {
        if (!this.scan || this.loading || !Configs.BlockSizes.includes(blockSize) ||
            !Configs.ShadowMapMethods.includes(shadowMapMethod)) return

        const settings = { ...this.configs, blockSize, shadowMapMethod }
        const currentMap = this.computes.distanceMap
        if (this.configs.skippingEnabled && !currentMap?.matches(settings))
            return this.rebuildAcceleration(settings)

        const map = currentMap?.matches(settings) ? currentMap : null
        this.installAcceleration(settings, map)
    }

    async rebuildAcceleration(settings)
    {
        this.loading = true
        const gui = this.gui
        gui.showLoading('Building acceleration map', this.scan.title, true)
        let map
        let error
        try
        {
            await afterPaint()
            map = await this.computes.rebuildAcceleration(settings, fraction => this.showBuildProgress(fraction))
            this.renderer.upload([map.texture])
            this.installAcceleration(settings, map, true)
            map = null
        }
        catch (cause)
        {
            error = cause
            map?.dispose()
            console.warn('Acceleration map rebuild failed', cause)
        }
        finally
        {
            this.loading = false
            gui.finishLoading(error, true)
            gui.syncAcceleration()
        }
    }

    showBuildProgress(fraction)
    {
        this.gui.updateLoadProgress(fraction)
        return afterPaint()
    }

    installAcceleration(settings, map, enabled = this.configs.skippingEnabled)
    {
        const oldMap = this.computes.distanceMap
        this.computes.current.distanceMap = map
        this.configs.blockSize = settings.blockSize
        this.configs.shadowMapMethod = settings.shadowMapMethod
        this.configs.set('skippingEnabled', enabled)
        this.gui.syncAcceleration(true)
        if (oldMap !== map) oldMap?.dispose()
    }

    invalidate()
    {
        this.uniformsDirty = true
        if (this.scan && !this.frameRequest)
            this.frameRequest = requestAnimationFrame(() => this.draw())
    }

    draw()
    {
        this.frameRequest = 0
        if (this.context.isContextLost()) return

        const now = performance.now()
        const moving = now < this.motionUntil
        const reduced = moving && this.motionQuality
        const bufferChanged = this.renderer.setMotionResolution(reduced)
        if (this.uniformsDirty || bufferChanged)
        {
            this.camera.update()
            this.world.update()
            this.gui.updateBuffer(this.context, reduced)
            this.uniformsDirty = false
        }

        this.renderer.update()
        this.recordFrame(performance.now())

        if (this.measureFPS)
            this.frameRequest = requestAnimationFrame(() => this.draw())

        clearTimeout(this.idleTimer)
        if (moving || !this.measureFPS)
        {
            this.idleTimer = setTimeout(() => {
                if (moving) this.invalidate()
                if (!this.measureFPS) this.resetFPS()
            }, moving ? Math.max(0, this.motionUntil - performance.now()) : settleTime)
        }
    }

    recordFrame(time)
    {
        if (this.lastFrame === undefined || time - this.lastFrame > settleTime && !this.measureFPS)
        {
            this.sampleStart = time
            this.sampleFrames = 0
        }
        else
        {
            this.sampleFrames++
            const elapsed = time - this.sampleStart
            if (elapsed >= fpsInterval)
            {
                this.gui.updateFPS(`${Math.round(1000 * this.sampleFrames / elapsed)} FPS`)
                this.sampleStart = time
                this.sampleFrames = 0
            }
        }
        this.lastFrame = time
    }

    resetFPS()
    {
        this.lastFrame = undefined
        this.gui.updateFPS(this.measureFPS ? 'Sampling…' : 'Idle')
    }
}

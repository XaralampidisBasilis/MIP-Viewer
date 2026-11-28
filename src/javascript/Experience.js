import { Scene } from 'three'
import Configs from './Configs'
import Sizes from './Utils/Sizes'
import { NIFTILoader } from './Utils/NIFTILoader'
import Camera from './Camera'
import Renderer from './Renderer'
import World from './World/World'
import Computes from './Computes/Computes'
import GUI from './GUI'
import RayTraversalOverlay from './World/MIPViewer/RayTraversalOverlay'
import sources from './sources'

const settleTime = 180
const fpsInterval = 500
const traversalSettings = new Set(['marchingMethod', 'skippingEnabled', 'bernsteinEnabled', 'variationEnabled'])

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
        this.abort = new AbortController()
        this.scene = new Scene()
        this.configs = new Configs()
        this.sizes = new Sizes(canvas, this.abort.signal)
        this.camera = new Camera()
        this.renderer = new Renderer()
        this.computes = new Computes()
        this.world = new World()
        this.loader = new NIFTILoader()
        this.motionQuality = true
        this.measureFPS = false
        this.gui = new GUI(this)
        this.rayInspection = new RayTraversalOverlay(this)

        this.sizes.on('resize', () => {
            this.camera.resize()
            this.renderer.resize()
            this.invalidate()
        })
        this.configs.on('change', event => {
            if (this.scan)
            {
                this.world.change(event)
                this.rayInspection.sync(traversalSettings.has(event.key))
                this.gui.syncViewer()
            }
            this.invalidate()
        })
        this.camera.on('change', () => {
            this.motionUntil = 0
            this.invalidate()
        })
        this.camera.on('motion', () => {
            this.motionUntil = performance.now() + settleTime
            this.invalidate()
        })
        this.camera.on('input', () => this.invalidate())
        canvas.addEventListener('webglcontextlost', () => {
            this.gui.setState('WebGL context lost. Reload the viewer.', 'error')
            this.measureFPS = false
            this.resetFPS()
        }, { signal: this.abort.signal })
        window.addEventListener('pagehide', event => {
            if (!event.persisted) this.destroy()
        }, { signal: this.abort.signal })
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
                if (!this.destroyed && event.lengthComputable && event.total > 0) gui.updateLoadProgress(event.loaded / event.total)
            })
            loadStatus('Decoding NIfTI')
            await afterPaint()
            if (this.destroyed) return
            const volume = this.loader.parse(data)
            const textureLimit = this.context.getParameter(this.context.MAX_3D_TEXTURE_SIZE)
            if (volume.dimensions.some(size => size > textureLimit))
                throw new Error(`This device supports up to ${textureLimit} voxels per texture axis.`)

            const scale = scan.scale ?? (this.configs.downscaleEnabled ? this.configs.downscaleFactor : 1)
            prepared = await this.computes.prepare(volume, scale, scan.local, async stage => {
                loadStatus(stage)
                await this.paintProgress()
            }, fraction => this.showBuildProgress(fraction))
            loadStatus('Uploading textures')
            await this.paintProgress()
            const textures = [prepared.volumeMap.texture]
            if (prepared.distanceMap) textures.push(prepared.distanceMap.texture)
            this.renderer.upload(textures)

            const oldMaps = this.computes.current
            this.computes.current = prepared
            prepared = null
            this.scan = scan
            this.motionUntil = 0
            this.rayInspection.clear(true)
            this.world.start()
            this.rayInspection.sync()
            gui.showScan(scan, this.computes.volumeMap)
            this.invalidate()
            this.computes.dispose(oldMaps)
        }
        catch (error)
        {
            this.computes.dispose(prepared)
            if (this.destroyed) return
            gui.finishLoading(error)
            console.warn('Scan load failed', error)
            return
        }
        finally
        {
            this.loading = false
            if (!this.destroyed)
            {
                gui.syncAcceleration()
                this.invalidate()
            }
        }
        gui.finishLoading()
    }

    setSkipping(enabled)
    {
        if (!this.scan || this.loading) return

        if (enabled && !this.computes.distanceMap?.matches(this.configs))
            return this.rebuildAcceleration(this.configs, true)

        this.configs.set('skippingEnabled', enabled)
    }

    timeAcceleration(settings)
    {
        if (!this.scan || this.loading || !Configs.BlockSizes.includes(settings.blockSize) ||
            !Configs.ShadowMapMethods.includes(settings.shadowMapMethod) ||
            !Configs.DistanceVariations.includes(settings.distanceVariation) ||
            !Number.isFinite(settings.errorTolerance) || settings.errorTolerance < 0 || settings.errorTolerance > 1) return

        return this.rebuildAcceleration(settings, this.configs.skippingEnabled, true)
    }

    async rebuildAcceleration(settings, enabled, timed = false)
    {
        this.loading = true
        const gui = this.gui
        if (timed) gui.setMapTiming()
        gui.showLoading('Building acceleration map', this.scan.title, true)
        let map
        let error
        try
        {
            await this.paintProgress()
            map = await this.computes.rebuildAcceleration(settings, fraction => this.showBuildProgress(fraction))
            if (this.destroyed) return
            this.renderer.upload([map.texture])
            this.installAcceleration(settings, map, enabled)
            const { buildMilliseconds } = map
            map = null
            if (timed) gui.setMapTiming(buildMilliseconds)
        }
        catch (cause)
        {
            error = cause
            if (!this.destroyed) console.warn('Acceleration map rebuild failed', cause)
        }
        finally
        {
            map?.dispose()
            this.loading = false
            if (!this.destroyed)
            {
                gui.finishLoading(error, true)
                this.invalidate()
            }
        }
    }

    showBuildProgress(fraction)
    {
        this.gui.updateLoadProgress(fraction)
        return this.paintProgress()
    }

    async paintProgress()
    {
        await afterPaint()
        if (this.destroyed) throw new Error('The viewer has closed.')
    }

    installAcceleration(settings, map, enabled = this.configs.skippingEnabled)
    {
        const oldMap = this.computes.distanceMap
        this.computes.current.distanceMap = map
        this.configs.blockSize = settings.blockSize
        this.configs.shadowMapMethod = settings.shadowMapMethod
        this.configs.distanceVariation = settings.distanceVariation
        this.configs.errorTolerance = settings.errorTolerance
        this.configs.set('skippingEnabled', enabled)
        if (oldMap !== map) oldMap?.dispose()
    }

    invalidate()
    {
        this.uniformsDirty = true
        if (!this.destroyed && this.scan && !this.frameRequest)
            this.frameRequest = requestAnimationFrame(time => this.draw(time))
    }

    draw(time)
    {
        this.frameRequest = 0
        if (this.context.isContextLost()) return

        const now = performance.now()
        const delta = Math.min((time - (this.cameraFrameTime ?? time - 1000 / 60)) / 1000, 1 / 30)
        this.cameraFrameTime = time
        const cameraMoved = this.camera.update(delta)
        if (cameraMoved)
        {
            this.uniformsDirty = true
            this.motionUntil = now + settleTime
        }
        const moving = now < this.motionUntil
        const reduced = moving && this.motionQuality
        this.renderViewport(reduced)
        this.recordFrame(performance.now())

        if ((this.measureFPS || cameraMoved) && !this.frameRequest)
            this.frameRequest = requestAnimationFrame(next => this.draw(next))

        clearTimeout(this.idleTimer)
        if (moving || !this.measureFPS)
        {
            this.idleTimer = setTimeout(() => {
                if (moving) this.invalidate()
                if (!this.measureFPS) this.resetFPS()
            }, moving ? Math.max(0, this.motionUntil - performance.now()) : settleTime)
        }
    }

    renderViewport(reduced)
    {
        const bufferChanged = this.renderer.setMotionResolution(reduced)
        if (this.uniformsDirty || bufferChanged)
        {
            this.world.update()
            this.rayInspection.update()
            this.gui.updateViewport()
            this.gui.updateBuffer(this.context, reduced)
            this.uniformsDirty = false
        }
        this.renderer.update()
    }

    renderForCapture()
    {
        this.sizes.updateSize()
        this.renderViewport(false)
        if (performance.now() < this.motionUntil) this.invalidate()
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

    destroy()
    {
        if (this.destroyed) return
        this.destroyed = true
        this.abort.abort()
        cancelAnimationFrame(this.frameRequest)
        clearTimeout(this.idleTimer)
        this.sizes.destroy()
        this.rayInspection.destroy()
        this.camera.destroy()
        this.world.viewer.destroy()
        this.computes.dispose(this.computes.current)
        this.renderer.instance.dispose()
    }
}

import { Camera, FloatType, GLSL3, Mesh, NearestFilter, NoBlending, PlaneGeometry, Scene,
    ShaderMaterial, Uniform, Vector2, Vector3, WebGLRenderTarget } from 'three'
import vertexShader from '../../../shaders/mip_viewer/inspection.vert.glsl'
import captureShader from '../../../shaders/mip_viewer/capture.glsl'
import profileShader from '../../../shaders/mip_viewer/profile.glsl'
import { setDefines } from './MIPViewer'

const headerColumns = 4
const maxBlockVisits = 4096
const profileSamples = 320

function frozenValues(uniform)
{
    return new Uniform(Object.fromEntries(Object.entries(uniform.value)
        .map(([name, value]) => [name, value?.clone ? value.clone() : value])))
}

export default class RayCapture
{
    constructor(viewer)
    {
        this.viewer = viewer
        this.renderer = viewer.renderer.instance
    }

    freeze(pixel)
    {
        const { u_transform, u_ray } = this.viewer.material.uniforms
        // Replay the same GPU unprojection and phase, even after the view or buffer has changed.
        // This snapshot resolves to the same position and direction in the volume's render grid.
        return { pixel, u_transform: frozenValues(u_transform), u_ray: frozenValues(u_ray) }
    }

    prepare()
    {
        if (this.mesh) return
        if (!this.renderer.extensions.has('EXT_color_buffer_float'))
            throw new Error('Ray inspection requires floating-point color targets (EXT_color_buffer_float).')

        const uniforms = this.viewer.material.uniforms
        const material = (fragmentShader, passUniforms) => new ShaderMaterial({
            glslVersion: GLSL3, vertexShader, fragmentShader, uniforms: passUniforms,
            depthTest: false, depthWrite: false, blending: NoBlending,
        })
        this.captureMaterial = material(captureShader, { ...uniforms, u_capture_pixel: new Uniform(new Vector2()) })
        this.profileMaterial = material(profileShader, {
            u_volume: uniforms.u_volume,
            u_textures: uniforms.u_textures,
            u_profile_start: new Uniform(new Vector3()),
            u_profile_end: new Uniform(new Vector3()),
            u_profile_steps: new Uniform(profileSamples - 1),
        })
        this.camera = new Camera()
        this.scene = new Scene()
        this.mesh = new Mesh(new PlaneGeometry(2, 2), this.captureMaterial)
        this.mesh.frustumCulled = false
        this.scene.add(this.mesh)
        this.captureTarget = this.makeTarget(headerColumns, 2)
        this.profileTarget = this.makeTarget(profileSamples, 1)
    }

    makeTarget(width, height)
    {
        return new WebGLRenderTarget(width, height, {
            type: FloatType, minFilter: NearestFilter, magFilter: NearestFilter, depthBuffer: false,
        })
    }

    read(target, material)
    {
        const renderer = this.renderer
        const previous = renderer.getRenderTarget()
        const face = renderer.getActiveCubeFace()
        const level = renderer.getActiveMipmapLevel()
        const gl = renderer.getContext()
        const data = new Float32Array(target.width * target.height * 4).fill(NaN)
        try
        {
            renderer.setRenderTarget(target)
            if (gl.checkFramebufferStatus(gl.FRAMEBUFFER) !== gl.FRAMEBUFFER_COMPLETE)
                throw new Error('The GPU could not allocate the floating-point inspection target.')
            this.mesh.material = material
            renderer.render(this.scene, this.camera)
            renderer.readRenderTargetPixels(target, 0, 0, target.width, target.height, data)
        }
        finally
        {
            renderer.setRenderTarget(previous, face, level)
        }
        return data
    }

    capture(selection)
    {
        this.prepare()
        const skipping = this.viewer.skippingAvailable && !selection.u_ray.value.clip_near
        setDefines(this.captureMaterial, {
            ...this.viewer.material.defines, SKIPPING_ENABLED: Number(skipping), RAY_CAPTURE: 1, DEBUG_ENABLED: 1,
        })
        const { uniforms } = this.captureMaterial
        uniforms.u_transform = selection.u_transform
        uniforms.u_ray = selection.u_ray
        uniforms.u_capture_pixel.value.copy(selection.pixel)

        const target = this.captureTarget
        const limit = skipping
            ? Math.min(this.renderer.capabilities.maxTextureSize - headerColumns, maxBlockVisits, this.viewer.material.defines.MAX_BLOCKS)
            : 0
        const initialWidth = headerColumns + Math.min(128, limit)
        if (target.width < initialWidth || target.width > headerColumns + limit)
            target.setSize(initialWidth, 2)

        let data = this.read(target, this.captureMaterial)
        if (data[15] !== 2) throw new Error('The GPU could not read back the selected ray.')
        const state = data[3]
        if (state === -1) return { state }
        const blockVisitCount = data[11]
        if (state !== 1 || !Number.isInteger(blockVisitCount) || blockVisitCount < 0)
            throw new Error('The GPU could not read back the selected ray.')

        const recorded = Math.min(blockVisitCount, limit)
        if (recorded > target.width - headerColumns)
        {
            target.setSize(recorded + headerColumns, 2)
            data = this.read(target, this.captureMaterial)
            if (data[15] !== 2 || data[3] !== 1 || data[11] !== blockVisitCount)
                throw new Error('The GPU could not read back the block visits.')
        }

        const row = target.width * 4
        const origin = new Vector3().fromArray(data, 0)
        const direction = new Vector3().fromArray(data, row)
        const { dominant_axis: dominantAxis, sign_direction: signs } = selection.u_ray.value
        const reversed = data[row + 3] === 1
        const [start, end, volumeEntry, phase] = data.subarray(4, 8)
        const [peak, hasWinner, tied] = data.subarray(8, 11)
        if (!Number.isFinite(start) || !Number.isFinite(end) || end <= start ||
            !Number.isFinite(volumeEntry) || !Number.isFinite(peak))
            throw new Error('The GPU could not read back the selected ray.')
        const winner = hasWinner ? new Vector3().fromArray(data, row + 4) : null
        const [cells, traces, blocks, skips] = data.subarray(row + 8, row + 12)
        const mmPerStep = direction.clone().multiply(this.viewer.computes.volumeMap.spacing).length() * 1000
        const depthAt = distance => Math.max(0, (distance - volumeEntry) * (reversed ? -mmPerStep : mmPerStep))
        const sweepDistanceAt = distance => (distance - start) * mmPerStep
        const pointAt = distance => origin.clone().addScaledVector(direction, distance)
        const blockVisits = Array.from({ length: recorded }, (_, index) => {
            const column = (headerColumns + index) * 4
            const [type, entry, exit, detail] = data.subarray(column, column + 4)
            const coords = data.subarray(row + column, row + column + 3)
            if ((type !== 1 && type !== 2) || !Number.isFinite(entry) || !Number.isFinite(exit) ||
                !Number.isInteger(detail) || detail < 1 || !coords.every(Number.isInteger))
                throw new Error('The GPU could not read back the block visits.')
            return {
                shadowed: type === 1, start: Math.max(start, entry), end: Math.min(end, exit), detail,
                coords,
            }
        })
        return {
            state, origin, direction, dominantAxis, signs, reversed, start, end, phase, peak, winner, tied: Boolean(tied), skipping,
            depth: winner ? depthAt(data[row + 7]) : null,
            winnerSweepDistance: winner ? sweepDistanceAt(data[row + 7]) : null,
            sweepDistanceAt, pointAt, blockVisits, blockVisitCount,
            cells, traces, blocks, skips, fetches: data[12] + data[13], updates: data[14],
        }
    }

    profile(ray)
    {
        const { uniforms } = this.profileMaterial
        uniforms.u_profile_start.value.copy(ray.pointAt(ray.start))
        uniforms.u_profile_end.value.copy(ray.pointAt(ray.end))
        const data = this.read(this.profileTarget, this.profileMaterial)
        const values = Array.from({ length: profileSamples }, (_, index) => data[index * 4])
        if (!values.every(Number.isFinite)) throw new Error('The GPU could not read back the intensity profile.')
        return { values, start: 0, end: ray.sweepDistanceAt(ray.end) }
    }

    destroy()
    {
        if (!this.mesh) return
        this.mesh.geometry.dispose()
        this.captureMaterial.dispose()
        this.profileMaterial.dispose()
        this.captureTarget.dispose()
        this.profileTarget.dispose()
        this.mesh = null
    }
}

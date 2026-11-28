import { Camera, GLSL3, Mesh, PlaneGeometry, Scene, ShaderMaterial, WebGLRenderTarget } from 'three'
import turboShader from '../../shaders/mip_viewer/chunks/utils/colors/colormap/turbo.glsl'
import vertexShader from '../../shaders/mip_viewer/inspection.vert.glsl'

const countFormat = new Intl.NumberFormat()
const counters = {
    901: ['Cells', 'MAX_CELLS'], 902: ['Traces', 'MAX_TRACES'], 903: ['MIP updates', 'MAX_CELLS'],
    904: ['Maxima', 'MAX_CELLS'], 905: ['Blocks', 'MAX_BLOCKS'], 907: ['Fetches', 'MAX_CELLS', 'MAX_BLOCKS'],
    908: ['Volume fetches', 'MAX_CELLS'], 909: ['Distance fetches', 'MAX_BLOCKS'],
}

function drawRamp(renderer, ramp, overflow)
{
    const width = ramp.width
    const target = new WebGLRenderTarget(width, 2, { depthBuffer: false })
    const previous = renderer.getRenderTarget()
    const face = renderer.getActiveCubeFace()
    const level = renderer.getActiveMipmapLevel()
    const scene = new Scene()
    const geometry = new PlaneGeometry(2, 2)
    const material = new ShaderMaterial({
        glslVersion: GLSL3, vertexShader,
        fragmentShader: `
            ${turboShader}
            out vec4 fragColor;
            void main()
            {
                float t = (gl_FragCoord.x - 0.5) / ${(width - 1).toFixed(1)};
                if (gl_FragCoord.y > 1.0) t += 1.0;
                fragColor = vec4(turboBurn(t), 1.0);
            }
        `,
        depthTest: false, depthWrite: false,
    })
    const mesh = new Mesh(geometry, material)
    mesh.frustumCulled = false
    scene.add(mesh)
    const rowSize = width * 4
    const pixels = new Uint8Array(rowSize * 2)
    try
    {
        renderer.setRenderTarget(target)
        renderer.render(scene, new Camera())
        renderer.readRenderTargetPixels(target, 0, 0, width, 2, pixels)
    }
    finally
    {
        renderer.setRenderTarget(previous, face, level)
        target.dispose()
        geometry.dispose()
        material.dispose()
    }

    const colors = new Uint8ClampedArray(pixels.buffer)
    ramp.getContext('2d').putImageData(new ImageData(colors.subarray(0, rowSize), width, 1), 0, 0)
    overflow.getContext('2d').putImageData(new ImageData(colors.subarray(rowSize), width, 1), 0, 0)
}

export default class TraversalLegend
{
    constructor(elements, viewer, signal, invalidate)
    {
        this.elements = elements
        this.viewer = viewer
        this.overrides = new Map()
        const input = elements['counter-legend-maximum']
        const update = () => {
            this.sync()
            input.value = String(this.maximum)
            invalidate()
        }
        input.addEventListener('change', () => {
            if (input.validity.valid)
            {
                if (input.value === '') this.overrides.delete(this.option)
                else this.overrides.set(this.option, input.valueAsNumber)
            }
            update()
        }, { signal })
        input.addEventListener('keydown', event => {
            if (event.key !== 'Enter' && event.key !== 'Escape') return
            event.preventDefault()
            if (event.key === 'Escape') input.value = String(this.maximum)
            input.blur()
        }, { signal })
        elements['reset-counter'].addEventListener('click', () => {
            this.overrides.delete(this.option)
            update()
        }, { signal })
    }

    sync()
    {
        const { elements, viewer } = this
        const legend = elements['counter-legend']
        const { defines, uniforms } = viewer.material
        const debug = uniforms.u_debug.value
        const entry = defines.DEBUG_ENABLED && viewer.material.visible ? counters[debug.option] : null
        legend.hidden = !entry
        debug.counter_maximum = entry ? this.overrides.get(debug.option) ?? 0 : 0
        if (!entry) return
        if (!this.rampReady)
        {
            drawRamp(viewer.renderer.instance, elements['counter-legend-ramp'], elements['counter-legend-overflow'])
            this.rampReady = true
        }

        const [title, ...limits] = entry
        const reference = limits.reduce((sum, key) => sum + defines[key], 0)
        const maximum = debug.counter_maximum || reference
        if (this.option === debug.option && this.maximum === maximum && this.reference === reference) return
        this.option = debug.option
        this.maximum = maximum
        this.reference = reference
        elements['counter-legend-title'].textContent = title
        legend.setAttribute('aria-label', `${title} per ray`)
        elements['counter-legend-maximum'].value = String(maximum)
        elements['reset-counter'].setAttribute('aria-label', `Reset scale to ${countFormat.format(reference)}`)
        const counts = new Set([0, 0.25, 0.5, 0.75].map(fraction => Math.round(fraction * maximum)))
        counts.delete(maximum)
        elements['counter-legend-ticks'].replaceChildren(...Array.from(counts, count => {
            const tick = document.createElement('span')
            tick.style.bottom = `${count / maximum * 100}%`
            tick.textContent = countFormat.format(count)
            return tick
        }))
    }

    drawTo(context, viewport)
    {
        const legend = this.elements['counter-legend']
        if (legend.hidden) return
        const box = element => {
            const { left, top, width, height } = element.getBoundingClientRect()
            return [left - viewport.left, top - viewport.top, width, height]
        }
        const style = getComputedStyle(legend)
        context.save()
        context.fillStyle = style.backgroundColor
        context.fillRect(...box(legend))
        context.font = `${style.fontSize} ${style.fontFamily}`
        context.textBaseline = 'middle'
        const ramp = this.elements['counter-legend-ramp']
        const [left, , width] = box(ramp)
        for (const bar of [ramp, this.elements['counter-legend-overflow']])
        {
            const [x, y, w, h] = box(bar)
            context.save()
            context.translate(x, y + h)
            context.rotate(-Math.PI / 2)
            context.drawImage(bar, 0, 0, h, w)
            context.restore()
        }
        context.fillStyle = style.color
        const [tx, ty, , th] = box(this.elements['counter-legend-title'])
        context.fillText(this.elements['counter-legend-title'].textContent, tx, ty + th / 2)
        for (const tick of this.elements['counter-legend-ticks'].children)
        {
            const [x, y, , h] = box(tick)
            context.fillRect(left + width, y + h / 2, 7, 1)
            context.fillText(tick.textContent, x, y + h / 2)
        }
        const [x, y, , h] = box(this.elements['counter-legend-maximum'])
        context.fillRect(left + width, y + h / 2, 7, 1)
        context.fillText(countFormat.format(this.maximum), x, y + h / 2)
        context.restore()
    }
}

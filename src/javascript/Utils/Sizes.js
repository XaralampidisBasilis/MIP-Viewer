import EventEmitter from './EventEmitter'

export default class Sizes extends EventEmitter
{
    constructor(canvas, signal)
    {
        super()
        this.canvas = canvas
        this.updateSize()
        this.observer = new ResizeObserver(() => this.updateSize())
        this.observer.observe(canvas)
        window.addEventListener('resize', () => this.updateSize(), { signal })
    }

    updateSize()
    {
        const rectangle = this.canvas.getBoundingClientRect()
        const width = Math.max(1, Math.round(rectangle.width))
        const height = Math.max(1, Math.round(rectangle.height))
        const pixelRatio = window.devicePixelRatio
        if (width === this.width && height === this.height && pixelRatio === this.pixelRatio) return
        this.width = width
        this.height = height
        this.pixelRatio = pixelRatio
        this.trigger('resize')
    }

    destroy()
    {
        this.observer.disconnect()
    }
}

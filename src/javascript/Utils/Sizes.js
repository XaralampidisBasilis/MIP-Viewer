import EventEmitter from './EventEmitter'

export default class Sizes extends EventEmitter
{
    constructor(canvas)
    {
        super()
        this.canvas = canvas
        this.updateSize()
        this.observer = new ResizeObserver(() => this.updateSize())
        this.observer.observe(canvas)
        window.addEventListener('resize', () => this.updateSize())
    }

    updateSize()
    {
        const rectangle = this.canvas.getBoundingClientRect()
        const width = Math.max(1, Math.round(rectangle.width))
        const height = Math.max(1, Math.round(rectangle.height))
        if (width === this.width && height === this.height) return
        this.width = width
        this.height = height
        this.trigger('resize')
    }
}

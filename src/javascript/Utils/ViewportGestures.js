const mouseButtonMasks = [1, 4, 2]
const zoomPerPixel = -Math.log(0.95) * 0.7 / 100

export default class ViewportGestures
{
    constructor(experience)
    {
        const { camera, canvas, abort } = experience
        this.camera = camera
        this.canvas = canvas
        this.pointers = new Map()
        const options = { signal: abort.signal }
        canvas.addEventListener('contextmenu', event => event.preventDefault(), options)
        canvas.addEventListener('pointerdown', event => {
            if (experience.scan) this.start(event)
        }, options)
        canvas.addEventListener('pointermove', event => this.move(event), options)
        for (const event of ['pointerup', 'pointercancel', 'lostpointercapture'])
            canvas.addEventListener(event, ({ pointerId }) => this.end(pointerId), options)
        window.addEventListener('blur', () => this.cancel(), options)
        abort.signal.addEventListener('abort', () => this.cancel(), { once: true })
        canvas.addEventListener('wheel', event => {
            if (!experience.scan) return
            event.preventDefault()
            const rect = canvas.getBoundingClientRect()
            const unit = event.deltaMode === 1 ? 16 : event.deltaMode === 2 ? 100 : 1
            const speed = event.ctrlKey ? 10 * zoomPerPixel : zoomPerPixel
            const factor = Math.exp(-event.deltaY * unit * speed)
            this.zoomAt(factor, event.clientX, event.clientY, rect)
        }, { ...options, passive: false })
    }

    start(event)
    {
        const { pointerId, pointerType, button, clientX: x, clientY: y } = event
        const touch = pointerType === 'touch'
        const buttonMask = mouseButtonMasks[button]
        if (!buttonMask) return
        if (this.pointers.size && (!touch || !this.pointers.values().next().value.touch || this.pointers.size >= 2)) return
        if (button === 1) event.preventDefault()
        this.camera.interruptAlignment()
        this.canvas.focus({ preventScroll: true })
        this.canvas.setPointerCapture(pointerId)
        this.pointers.set(pointerId, { x, y, touch, button, buttonMask })
    }

    move(event)
    {
        const { pointerId, clientX: x, clientY: y } = event
        const pointer = this.pointers.get(pointerId)
        if (!pointer) return
        if (!pointer.touch && !(event.buttons & pointer.buttonMask))
        {
            this.end(pointerId)
            return
        }

        const dx = x - pointer.x
        const dy = y - pointer.y
        if (this.pointers.size === 2)
        {
            const [first, second] = this.pointers.values()
            const other = first === pointer ? second : first
            const previousDistance = Math.hypot(pointer.x - other.x, pointer.y - other.y)
            const distance = Math.hypot(x - other.x, y - other.y)
            this.camera.panBy(dx / 2, dy / 2)
            if (distance > 0 && previousDistance > 0)
                this.zoomAt(distance / previousDistance, (x + other.x) / 2, (y + other.y) / 2, this.canvas.getBoundingClientRect())
        }
        else if (pointer.button === 1)
            this.zoomAt(Math.exp(-dy * zoomPerPixel), x, y, this.canvas.getBoundingClientRect())
        else if (pointer.button === 2 || event.shiftKey || event.ctrlKey || event.metaKey)
            this.camera.panBy(dx, dy)
        else this.camera.orbitBy(dx, dy)

        pointer.x = x
        pointer.y = y
    }

    end(pointerId)
    {
        if (!this.pointers.delete(pointerId)) return
        if (this.canvas.hasPointerCapture(pointerId)) this.canvas.releasePointerCapture(pointerId)
    }

    cancel()
    {
        for (const pointerId of this.pointers.keys()) this.end(pointerId)
    }

    zoomAt(factor, x, y, { left, top, width, height })
    {
        this.camera.zoomBy(factor, 2 * (x - left) / width - 1, 1 - 2 * (y - top) / height)
    }
}

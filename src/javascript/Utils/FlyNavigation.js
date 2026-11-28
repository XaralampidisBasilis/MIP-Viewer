import { MathUtils, Vector2, Vector3 } from 'three'

const movementKeys = ['KeyW', 'KeyA', 'KeyS', 'KeyD', 'KeyR', 'KeyF']
const lookKeys = ['ArrowUp', 'ArrowDown', 'ArrowLeft', 'ArrowRight', 'KeyQ', 'KeyE']
const speedKeys = ['ShiftLeft', 'ShiftRight', 'Space']
const bindings = new Set([...movementKeys, ...lookKeys, ...speedKeys])

export default class FlyNavigation
{
    constructor(camera, canvas, target, { minZoom, maxZoom, speed, onChange, onInput })
    {
        this.camera = camera
        this.canvas = canvas
        this.target = target.clone()
        this.distance = Math.max(camera.position.distanceTo(target), camera.near * 2)
        this.minZoom = minZoom
        this.maxZoom = maxZoom
        this.speed = speed
        this.onChange = onChange
        this.keys = new Set()
        this.pointers = new Map()
        this.offset = new Vector3()
        this.abort = new AbortController()
        const options = { signal: this.abort.signal }
        canvas.style.touchAction = 'none'

        canvas.addEventListener('keydown', event => {
            if (!bindings.has(event.code) || event.defaultPrevented || event.ctrlKey || event.metaKey || event.altKey) return
            event.preventDefault()
            if (this.keys.has(event.code)) return
            this.keys.add(event.code)
            onInput()
        }, options)
        window.addEventListener('keyup', event => {
            if (this.keys.delete(event.code)) onInput()
        }, options)
        canvas.addEventListener('blur', () => this.resetInput(), options)
        window.addEventListener('blur', () => this.resetInput(), options)

        canvas.addEventListener('pointerdown', event => {
            if (event.pointerType === 'touch' ? this.pointers.size >= 2 : this.pointers.size || ![0, 2].includes(event.button)) return
            this.pointers.set(event.pointerId, { position: new Vector2(event.clientX, event.clientY), button: event.button })
            canvas.setPointerCapture(event.pointerId)
        }, options)
        canvas.addEventListener('pointermove', event => this.drag(event), options)
        for (const name of ['pointerup', 'pointercancel', 'lostpointercapture'])
            canvas.addEventListener(name, event => this.pointers.delete(event.pointerId), options)
        canvas.addEventListener('contextmenu', event => event.preventDefault(), options)
        canvas.addEventListener('wheel', event => {
            event.preventDefault()
            const pixels = event.deltaY * (event.deltaMode === 1 ? 16 : event.deltaMode === 2 ? canvas.clientHeight : 1)
            if (this.zoom(Math.exp(-pixels * 0.002), event.clientX, event.clientY)) onChange()
        }, { ...options, passive: false })
    }

    drag(event)
    {
        const pointer = this.pointers.get(event.pointerId)
        if (!pointer) return
        const { clientX: x, clientY: y } = event
        const { position, button } = pointer
        const dx = x - position.x, dy = y - position.y
        if (!dx && !dy) return

        if (this.pointers.size === 2)
        {
            const [other] = Array.from(this.pointers.values()).filter(item => item !== pointer)
            const previous = position.distanceTo(other.position)
            this.pan(dx / 2, dy / 2)
            this.zoom(Math.hypot(x - other.position.x, y - other.position.y) / Math.max(1, previous),
                (x + other.position.x) / 2, (y + other.position.y) / 2)
        }
        else if (button === 2) this.pan(dx, dy)
        else this.look(-dx * 0.002, -dy * 0.002, 0)
        position.set(x, y)
        this.onChange()
    }

    look(yaw, pitch, roll)
    {
        const { camera, target } = this
        camera.rotateY(yaw)
        camera.rotateX(pitch)
        camera.rotateZ(roll)
        target.copy(camera.position).add(this.offset.set(0, 0, -this.distance).applyQuaternion(camera.quaternion))
    }

    translate(x, y, z)
    {
        const { camera, target } = this
        const step = this.offset.set(x, y, z).applyQuaternion(camera.quaternion)
        camera.position.add(step)
        target.add(step)
    }

    pan(dx, dy)
    {
        const unitsPerPixel = 2 / (this.camera.zoom * Math.max(1, this.canvas.clientHeight))
        this.translate(-dx * unitsPerPixel, dy * unitsPerPixel, 0)
    }

    zoom(factor, x, y)
    {
        const { camera } = this
        const previous = camera.zoom
        camera.zoom = MathUtils.clamp(previous * factor, this.minZoom, this.maxZoom)
        if (camera.zoom === previous) return false
        const bounds = this.canvas.getBoundingClientRect()
        const delta = 2 * (1 / previous - 1 / camera.zoom) / Math.max(1, bounds.height)
        this.translate((x - bounds.left - bounds.width / 2) * delta, (bounds.top + bounds.height / 2 - y) * delta, 0)
        camera.updateProjectionMatrix()
        return true
    }

    update(delta)
    {
        const { keys } = this
        const axis = (positive, negative) => Number(keys.has(positive)) - Number(keys.has(negative))
        const yaw = axis('ArrowLeft', 'ArrowRight')
        const pitch = axis('ArrowUp', 'ArrowDown')
        const roll = axis('KeyQ', 'KeyE')
        const x = axis('KeyD', 'KeyA'), y = axis('KeyR', 'KeyF'), z = axis('KeyS', 'KeyW')
        if (!delta || !(yaw || pitch || roll || x || y || z)) return false
        if (yaw || pitch || roll) this.look(yaw * delta * 0.8, pitch * delta * 0.8, roll * delta * 0.8)
        if (x || y || z)
        {
            const multiplier = keys.has('ShiftLeft') || keys.has('ShiftRight') ? 0.05 : (keys.has('Space') ? 5 : 1)
            const step = delta * this.speed * multiplier / Math.hypot(x, y, z)
            this.translate(x * step, y * step, z * step)
        }
        return true
    }

    resetInput()
    {
        this.keys.clear()
        for (const id of this.pointers.keys())
            if (this.canvas.hasPointerCapture(id)) this.canvas.releasePointerCapture(id)
        this.pointers.clear()
    }

    dispose()
    {
        this.abort.abort()
        this.resetInput()
        this.canvas.style.touchAction = ''
    }
}

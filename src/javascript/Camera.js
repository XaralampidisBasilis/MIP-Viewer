import { MathUtils, OrthographicCamera, Vector3 } from 'three'
import { OrbitControls } from 'three/examples/jsm/controls/OrbitControls.js'
import Experience from './Experience'
import EventEmitter from './Utils/EventEmitter'
import FlyNavigation from './Utils/FlyNavigation'

const frameDirection = new Vector3(1, 1, 1).normalize()

export default class Camera extends EventEmitter
{
    constructor()
    {
        super()
        const { sizes, canvas, scene, abort } = new Experience()
        this.sizes = sizes
        this.canvas = canvas
        this.instance = new OrthographicCamera(-1, 1, 1, -1, 0.001, 10)
        this.instance.position.set(1, 1, 1)
        this.center = new Vector3()
        this.size = new Vector3(1, 1, 1)
        this.setZoomLimits(1)
        scene.add(this.instance)
        this.resize()
        canvas.addEventListener('pointerdown', () => canvas.focus({ preventScroll: true }), { signal: abort.signal })
        canvas.addEventListener('pointermove', event => {
            // OrbitControls filters small changes in world units. Render fine drags at high zoom too.
            if (this.mode === 'orbit' && (event.pointerType === 'touch' || canvas.hasPointerCapture(event.pointerId)))
                this.trigger('motion')
        }, { signal: abort.signal })
        this.mode = 'orbit'
        this.bindControls(new Vector3())
    }

    get target()
    {
        return this.controls.target
    }

    setMode(mode)
    {
        if (mode === this.mode) return
        const camera = this.instance
        const forward = camera.getWorldDirection(new Vector3())
        const depth = this.center.clone().sub(camera.position).dot(forward)
        const target = camera.position.clone().addScaledVector(forward, depth)
        this.mode = mode
        if (mode === 'fly') this.moveToFront()
        else
        {
            // Keep the same screen center while restoring a full-volume orbit.
            const distance = this.size.length() + target.distanceTo(this.center)
            camera.position.copy(target).addScaledVector(forward, -distance)
        }
        this.bindControls(target)
        this.trigger('change')
    }

    bindControls(target)
    {
        this.controls?.dispose()
        const { instance, canvas, minZoom, maxZoom } = this
        if (this.mode === 'fly')
        {
            this.controls = new FlyNavigation(instance, canvas, {
                minZoom, maxZoom, extent: this.size.length(),
                onChange: () => this.trigger('motion'),
                onInput: () => this.trigger('input'),
            })
        }
        else
        {
            const orbit = new OrbitControls(instance, canvas)
            orbit.target.copy(target)
            orbit.minZoom = minZoom
            orbit.maxZoom = maxZoom
            orbit.rotateSpeed = 0.42
            orbit.zoomSpeed = 0.7
            orbit.zoomToCursor = true
            orbit.update()
            orbit.addEventListener('change', () => this.trigger('motion'))
            orbit.addEventListener('start', () => this.trigger('input'))
            orbit.addEventListener('end', () => this.trigger('input'))
            this.controls = orbit
        }
    }

    frameBounds(center, size, displayScale, orientation)
    {
        const diagonal = size.length()
        const fit = diagonal * 1.2 / Math.min(1, this.aspect)
        const camera = this.instance
        this.center.copy(center)
        this.size.copy(size)
        this.setClipping(diagonal, displayScale)
        this.setZoomLimits(displayScale)
        const direction = frameDirection.clone()
        camera.up.set(0, 1, 0)
        if (orientation)
        {
            const patientToDisplay = orientation.clone().transpose()
            direction.set(0.7, 1, 0.45).normalize().applyMatrix3(patientToDisplay)
            camera.up.set(0, 0, 1).applyMatrix3(patientToDisplay).normalize()
        }
        camera.position.copy(center).addScaledVector(direction, diagonal)
        camera.zoom = MathUtils.clamp(2 / fit, this.minZoom, this.maxZoom)
        camera.lookAt(center)
        if (this.mode === 'fly') this.moveToFront()
        camera.updateProjectionMatrix()
        this.bindControls(center)
        this.trigger('change')
    }

    setClipping(diagonal, displayScale)
    {
        this.instance.near = Math.min(0.001 * displayScale, diagonal / 250)
        this.instance.far = Math.max(10 * displayScale, diagonal * 8)
    }

    setZoomLimits(displayScale)
    {
        this.displayScale = displayScale
        this.minZoom = 0.05 / displayScale
        this.maxZoom = 64 / displayScale
    }

    align(normal, up)
    {
        const camera = this.instance
        camera.position.copy(this.center).addScaledVector(normal, this.size.length())
        camera.up.copy(up)
        camera.lookAt(this.center)
        if (this.mode === 'fly') this.moveToFront()
        this.bindControls(this.center)
        this.trigger('change')
    }

    moveToFront()
    {
        const camera = this.instance
        const forward = camera.getWorldDirection(new Vector3())
        const depth = this.center.clone().sub(camera.position).dot(forward)
        const { x, y, z } = this.size
        const halfDepth = (x * Math.abs(forward.x) + y * Math.abs(forward.y) + z * Math.abs(forward.z)) / 2
        camera.position.addScaledVector(forward, depth - halfDepth - camera.near - this.size.length() * 0.005)
    }

    zoomBy(factor)
    {
        const camera = this.instance
        camera.zoom = MathUtils.clamp(camera.zoom * factor, this.minZoom, this.maxZoom)
        camera.updateProjectionMatrix()
        this.trigger('change')
    }

    changeSpace(previousSize, nextSize)
    {
        const scale = nextSize.clone().divide(previousSize)
        const camera = this.instance
        const target = this.target.clone().multiply(scale)
        const right = new Vector3(1, 0, 0).applyQuaternion(camera.quaternion).divide(scale)
        const back = new Vector3(0, 0, 1).applyQuaternion(camera.quaternion).multiply(scale)
        const determinant = scale.x * scale.y * scale.z
        // Preserve the grid-space viewing direction and the projected area around the focus.
        const viewScale = Math.sqrt(determinant / back.length())
        const displayScale = this.displayScale * Math.cbrt(determinant)
        this.setZoomLimits(displayScale)
        this.center.multiply(scale)
        this.size.copy(nextSize)
        this.setClipping(nextSize.length(), displayScale)
        camera.position.multiply(scale)
        camera.up.crossVectors(back, right).normalize()
        camera.lookAt(target)
        camera.zoom = MathUtils.clamp(camera.zoom / viewScale, this.minZoom, this.maxZoom)
        camera.updateProjectionMatrix()
        this.bindControls(target)
        this.trigger('change')
    }

    get aspect()
    {
        return this.sizes.width / this.sizes.height
    }

    resize()
    {
        this.instance.left = -this.aspect
        this.instance.right = this.aspect
        this.instance.updateProjectionMatrix()
    }

    update(delta)
    {
        return this.mode === 'fly' && this.controls.update(delta)
    }

    destroy()
    {
        this.controls.dispose()
        this.instance.removeFromParent()
    }
}

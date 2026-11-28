import { MathUtils, Matrix4, OrthographicCamera, Quaternion, Vector3 } from 'three'
import { OrbitControls } from 'three/examples/jsm/controls/OrbitControls.js'
import Experience from './Experience'
import EventEmitter from './Utils/EventEmitter'

const frameDirection = new Vector3(1, 1, 1).normalize()
const alignmentDuration = 400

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
        const interruptAlignment = () => this.interruptAlignment()
        canvas.addEventListener('pointerdown', interruptAlignment, { capture: true, signal: abort.signal })
        canvas.addEventListener('wheel', interruptAlignment, { capture: true, passive: true, signal: abort.signal })
        canvas.addEventListener('pointerdown', () => canvas.focus({ preventScroll: true }), { signal: abort.signal })
        canvas.addEventListener('pointermove', event => {
            // OrbitControls filters small changes in world units. Render fine drags at high zoom too.
            if (event.pointerType === 'touch' || canvas.hasPointerCapture(event.pointerId))
                this.trigger('motion')
        }, { signal: abort.signal })
        this.bindControls(new Vector3())
    }

    get target()
    {
        return this.controls.target
    }

    bindControls(target)
    {
        this.alignment = null
        this.controls?.dispose()
        const { instance, canvas, minZoom, maxZoom } = this
        const orbit = new OrbitControls(instance, canvas)
        orbit.target.copy(target)
        orbit.minZoom = minZoom
        orbit.maxZoom = maxZoom
        orbit.rotateSpeed = 0.42
        orbit.zoomSpeed = 0.7
        orbit.zoomToCursor = true
        orbit.update()
        orbit.addEventListener('change', () => this.trigger('motion'))
        this.controls = orbit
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
        this.bindControls(this.center)
        this.trigger('change')
    }

    alignRayGroup(direction, dimensions)
    {
        // Convert the voxel-space viewing side to the current display space.
        const normal = direction.clone().multiply(this.size).divide(dimensions).normalize()
        const { quaternion } = this.instance
        const up = new Vector3(0, 1, 0).applyQuaternion(quaternion)
        if (Math.abs(up.dot(normal)) > 0.98) up.set(1, 0, 0).applyQuaternion(quaternion)
        this.animateAlignment(normal, up)
    }

    animateAlignment(normal, up)
    {
        if (window.matchMedia('(prefers-reduced-motion: reduce)').matches)
        {
            this.align(normal, up)
            return
        }
        this.alignment = {
            startTime: performance.now(),
            fromRotation: this.instance.quaternion.clone(),
            toRotation: new Quaternion().setFromRotationMatrix(new Matrix4().lookAt(normal, new Vector3(), up)),
            fromTarget: this.target.clone(),
            fromDistance: this.instance.position.distanceTo(this.target),
            toDistance: this.size.length(),
            up,
        }
        this.trigger('change')
    }

    updateAlignment(now)
    {
        const turn = this.alignment
        if (!turn) return false
        const progress = Math.min(1, (now - turn.startTime) / alignmentDuration)
        const eased = progress * progress * (3 - 2 * progress)
        const camera = this.instance
        camera.quaternion.slerpQuaternions(turn.fromRotation, turn.toRotation, eased)
        this.target.lerpVectors(turn.fromTarget, this.center, eased)
        const distance = MathUtils.lerp(turn.fromDistance, turn.toDistance, eased)
        camera.position.set(0, 0, distance).applyQuaternion(camera.quaternion).add(this.target)
        if (progress === 1)
        {
            camera.up.copy(turn.up)
            this.bindControls(this.center)
        }
        return true
    }

    interruptAlignment()
    {
        if (!this.alignment) return
        // Rebind before OrbitControls handles the input so it starts from the visible pose.
        this.instance.up.set(0, 1, 0).applyQuaternion(this.instance.quaternion)
        this.bindControls(this.target)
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

    destroy()
    {
        this.alignment = null
        this.controls.dispose()
        this.instance.removeFromParent()
    }
}

import { MathUtils, Matrix4, OrthographicCamera, Quaternion, Vector3 } from 'three'
import Experience from './Experience'
import EventEmitter from './Utils/EventEmitter'

const screenRight = new Vector3(1, 0, 0)
const screenUp = new Vector3(0, 1, 0)
const screenBack = new Vector3(0, 0, 1)
const origin = new Vector3()
const lookAt = new Matrix4()
const alignmentDuration = 400
const elevationLimit = Math.PI / 2 - 1e-4

export default class Camera extends EventEmitter
{
    constructor()
    {
        super()
        const { sizes, scene } = new Experience()
        this.sizes = sizes
        this.instance = new OrthographicCamera(-1, 1, 1, -1, 0.001, 10)
        this.pivot = new Vector3()
        this.focus = new Vector3()
        this.size = new Vector3()
        this.displayFromWorld = new Vector3()
        this.back = new Vector3()
        this.offset = new Vector3()
        this.yaw = new Quaternion()
        this.pitch = new Quaternion()
        this.previousRotation = new Quaternion()
        scene.add(this.instance)
        this.resize()
    }

    frameBounds(center, size, physicalSize, orientation)
    {
        this.pivot.copy(center)
        this.patientToWorld = orientation?.clone().transpose()
        this.displayFromWorld.copy(size).divide(physicalSize)
        this.setBounds(size)
        this.resetView()
    }

    setBounds(size)
    {
        this.size.copy(size)
        this.distance = size.length()
        const { x, y, z } = this.displayFromWorld
        const displayScale = Math.cbrt(x * y * z)
        const camera = this.instance
        camera.near = Math.min(0.001 * displayScale, this.distance / 250)
        camera.far = Math.max(10 * displayScale, this.distance * 8)
        this.minZoom = 0.05 / displayScale
        this.maxZoom = 64 / displayScale
    }

    resetView()
    {
        this.alignment = null
        const normal = new Vector3(1, 1, 1)
        const up = screenUp.clone()
        if (this.patientToWorld)
        {
            normal.set(0.7, 1, 0.45).applyMatrix3(this.patientToWorld)
            up.copy(screenBack).applyMatrix3(this.patientToWorld)
        }
        normal.multiply(this.displayFromWorld)
        up.multiply(this.displayFromWorld).normalize()
        this.setRotation(this.rotationFor(normal, up), up)
        this.fitView()
    }

    fitView()
    {
        this.interruptAlignment()
        const camera = this.instance
        const extentAlong = axis => {
            const { x, y, z } = this.offset.copy(axis).applyQuaternion(camera.quaternion)
            return Math.abs(x) * this.size.x + Math.abs(y) * this.size.y + Math.abs(z) * this.size.z
        }
        const fit = Math.max(extentAlong(screenRight) / this.aspect, extentAlong(screenUp))
        camera.zoom = 2 / (1.2 * fit)
        this.minZoom = Math.min(this.minZoom, camera.zoom)
        this.maxZoom = Math.max(this.maxZoom, camera.zoom)
        this.focus.copy(this.pivot)
        this.updatePosition()
        camera.updateProjectionMatrix()
        this.trigger('change')
    }

    rotationFor(normal, up)
    {
        return new Quaternion().setFromRotationMatrix(lookAt.lookAt(normal, origin, up))
    }

    setRotation(rotation, up)
    {
        this.instance.quaternion.copy(rotation)
        this.instance.up.copy(up)
    }

    updatePosition()
    {
        const camera = this.instance
        this.back.copy(screenBack).applyQuaternion(camera.quaternion)
        // Keep the clipping planes at a fixed distance from the scan along the view axis.
        const distance = this.distance + this.offset.subVectors(this.pivot, this.focus).dot(this.back)
        camera.position.copy(this.focus).addScaledVector(this.back, distance)
    }

    orbitBy(dx, dy)
    {
        if (!dx && !dy) return
        const camera = this.instance
        const radiansPerPixel = 0.42 * 2 * Math.PI / this.sizes.height
        const elevation = Math.asin(MathUtils.clamp(this.back.dot(camera.up), -1, 1))
        const pitch = elevation - MathUtils.clamp(elevation + dy * radiansPerPixel, -elevationLimit, elevationLimit)
        this.yaw.setFromAxisAngle(camera.up, -dx * radiansPerPixel)
        this.pitch.setFromAxisAngle(screenRight, pitch)
        this.previousRotation.copy(camera.quaternion).invert()
        camera.quaternion.premultiply(this.yaw).multiply(this.pitch).normalize()
        // Rotate the camera and its framing together around the fixed scan pivot.
        this.focus.sub(this.pivot).applyQuaternion(this.previousRotation).applyQuaternion(camera.quaternion).add(this.pivot)
        this.updatePosition()
        this.trigger('motion')
    }

    panBy(dx, dy)
    {
        if (!dx && !dy) return
        const camera = this.instance
        const unitsPerPixel = 2 / (camera.zoom * this.sizes.height)
        this.focus.add(this.offset.set(-dx * unitsPerPixel, dy * unitsPerPixel, 0).applyQuaternion(camera.quaternion))
        this.updatePosition()
        this.trigger('motion')
    }

    zoomBy(factor, x = 0, y = 0)
    {
        this.interruptAlignment()
        const camera = this.instance
        const zoom = MathUtils.clamp(camera.zoom * factor, this.minZoom, this.maxZoom)
        if (zoom === camera.zoom) return
        const shift = 1 / camera.zoom - 1 / zoom
        this.focus.add(this.offset.set(x * this.aspect * shift, y * shift, 0).applyQuaternion(camera.quaternion))
        this.updatePosition()
        camera.zoom = zoom
        camera.updateProjectionMatrix()
        this.trigger('motion')
    }

    alignPhysical(normal, up)
    {
        this.animateAlignment(normal.clone().multiply(this.displayFromWorld), up.clone().multiply(this.displayFromWorld))
    }

    alignRayGroup(direction, dimensions)
    {
        this.interruptAlignment()
        // Convert the voxel-space viewing side to the current display space.
        const normal = direction.clone().multiply(this.size).divide(dimensions).normalize()
        const up = this.instance.up.clone()
        if (Math.abs(up.dot(normal)) > 0.98)
            up.copy(screenRight).applyQuaternion(this.instance.quaternion)
        this.animateAlignment(normal, up)
    }

    animateAlignment(normal, up)
    {
        const rotation = this.rotationFor(normal, up)
        up.normalize()
        if (window.matchMedia('(prefers-reduced-motion: reduce)').matches)
        {
            this.alignment = null
            this.setRotation(rotation, up)
            this.updatePosition()
        }
        else
        {
            this.alignment = {
                startTime: performance.now(),
                from: this.instance.quaternion.clone(),
                to: rotation,
                up,
            }
        }
        this.trigger('change')
    }

    updateAlignment(now)
    {
        const turn = this.alignment
        if (!turn) return false
        const progress = Math.min(1, (now - turn.startTime) / alignmentDuration)
        const eased = progress * progress * (3 - 2 * progress)
        this.instance.quaternion.slerpQuaternions(turn.from, turn.to, eased)
        if (progress === 1)
        {
            this.instance.up.copy(turn.up)
            this.alignment = null
        }
        this.updatePosition()
        return true
    }

    interruptAlignment()
    {
        if (!this.alignment) return
        this.alignment = null
        this.instance.up.copy(screenUp).applyQuaternion(this.instance.quaternion)
        this.trigger('change')
    }

    changeSpace(previousSize, nextSize, nextCenter)
    {
        this.interruptAlignment()
        const scale = nextSize.clone().divide(previousSize)
        const camera = this.instance
        const back = this.back.clone().multiply(scale)
        const up = camera.up.clone().multiply(scale).normalize()
        // Preserve the grid-space viewing direction and the projected area around the focus.
        const viewScale = Math.sqrt(scale.x * scale.y * scale.z / back.length())
        this.focus.sub(this.pivot).multiply(scale).add(nextCenter)
        this.pivot.copy(nextCenter)
        this.displayFromWorld.multiply(scale)
        this.setBounds(nextSize)
        this.setRotation(this.rotationFor(back, up), up)
        this.updatePosition()
        camera.zoom = MathUtils.clamp(camera.zoom / viewScale, this.minZoom, this.maxZoom)
        camera.updateProjectionMatrix()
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
        this.instance.removeFromParent()
    }
}

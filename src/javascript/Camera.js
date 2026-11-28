import { MathUtils, OrthographicCamera, Vector3 } from 'three'
import { ArcballControls } from 'three/examples/jsm/controls/ArcballControls.js'
import Experience from './Experience'
import EventEmitter from './Utils/EventEmitter'

const frameDirection = new Vector3(1, 1, 1).normalize()

export default class Camera extends EventEmitter
{
    constructor()
    {
        super()
        const { sizes, canvas, scene } = new Experience()
        this.sizes = sizes
        this.instance = new OrthographicCamera(-1, 1, 1, -1, 0.001, 10)
        this.instance.position.set(1, 1, 1)
        scene.add(this.instance)
        this.resize()

        this.controls = new ArcballControls(this.instance, canvas, scene)
        this.controls.enableAnimations = false
        this.controls.enableGrid = false
        this.controls.cursorZoom = true
        this.controls.rotateSpeed = 0.75
        this.controls.scaleFactor = 1.08
        this.controls.minZoom = 0.05
        this.controls.maxZoom = 64
        this.controls.wMax = this.controls.maxZoom
        this.controls.adjustNearFar = false
        this.controls.setGizmosVisible(false)
        this.update()
    }

    frameBounds(center, size)
    {
        const diagonal = size.length()
        const radius = Math.max(diagonal * 0.5, 0.001)
        const fit = Math.max(diagonal * 1.2 / Math.min(1, this.aspect), 0.001)
        const camera = this.instance

        // Reset Arcball's center as well as the camera after panning or cursor zoom.
        this.controls.reset()
        camera.position.copy(center).addScaledVector(frameDirection, radius * 2)
        camera.near = Math.min(0.001, radius * 0.1)
        camera.far = Math.max(10, radius * 8)
        camera.zoom = MathUtils.clamp(2 / fit, this.controls.minZoom, this.controls.maxZoom)
        camera.up.set(0, 1, 0)
        this.controls.target.copy(center)
        camera.updateProjectionMatrix()
        this.update()
        this.controls.saveState()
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

    update()
    {
        this.controls.update()
        this.instance.updateWorldMatrix(true, false)
    }
}

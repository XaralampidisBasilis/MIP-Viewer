import { Vector3 } from 'three'
import Experience from '../Experience'
import MIPViewer from './MIPViewer/MIPViewer'

export default class World
{
    constructor()
    {
        const { scene, camera } = new Experience()
        this.scene = scene
        this.camera = camera
        this.viewer = new MIPViewer()
    }

    start()
    {
        this.viewer.start()
        if (!this.viewer.mesh.parent) this.scene.add(this.viewer.mesh)
        this.startCameraFromViewer()
    }

    startCameraFromViewer()
    {
        const { size, patientOrientation } = this.viewer.computes.volumeMap
        const display = this.viewer.mesh.scale
        const scale = Math.cbrt(display.x / size.x * display.y / size.y * display.z / size.z)
        this.camera.frameBounds(new Vector3(), display, scale, patientOrientation)
    }

    update()
    {
        this.viewer.update()
    }

    change(event)
    {
        this.viewer.change(event)
    }
}

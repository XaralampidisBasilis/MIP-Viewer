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
        this.camera.frameBounds(this.viewer.mesh.position, this.viewer.mesh.scale, size, patientOrientation)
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

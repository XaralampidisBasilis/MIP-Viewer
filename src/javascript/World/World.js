import { Box3, Vector3 } from 'three'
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
        const bounds = new Box3().setFromObject(this.viewer.mesh)
        this.camera.frameBounds(bounds.getCenter(new Vector3()), bounds.getSize(new Vector3()))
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

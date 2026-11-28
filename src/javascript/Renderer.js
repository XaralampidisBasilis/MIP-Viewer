import { WebGLRenderer } from 'three'
import Experience from './Experience'

export default class Renderer
{
    constructor()
    {
        const { canvas, context, sizes, scene, camera } = new Experience()
        this.sizes = sizes
        this.scene = scene
        this.camera = camera
        this.instance = new WebGLRenderer({ canvas, context, antialias: false, depth: false })
        this.instance.setClearColor('#211d20', 1)
        this.setMotionResolution(false)
        this.resize()
    }

    resize()
    {
        this.instance.setSize(this.sizes.width, this.sizes.height, false)
    }

    setMotionResolution(reduced)
    {
        const full = Math.min(window.devicePixelRatio || 1, 1.25)
        const ratio = reduced ? full * 0.67 : full
        if (this.instance.getPixelRatio() === ratio) return false
        this.instance.setPixelRatio(ratio)
        return true
    }

    upload(textures)
    {
        const context = this.instance.getContext()
        for (const texture of textures)
        {
            this.instance.initTexture(texture)
            if (context.isContextLost() || context.getError() !== context.NO_ERROR)
                throw new Error('WebGL could not allocate the scan textures. Try a smaller volume.')
        }
    }

    update()
    {
        this.instance.render(this.scene, this.camera.instance)
    }
}

import { BoxGeometry, Data3DTexture, Mesh, RedIntegerFormat } from 'three'
import Experience from '../../Experience'
import Configs from '../../Configs'
import MIPMaterial from './MIPMaterial'
import { updateRaymarchUniforms } from './RaymarchUniforms'

export default class MIPViewer
{
    constructor()
    {
        const { renderer, computes, configs, camera } = new Experience()
        this.renderer = renderer
        this.computes = computes
        this.configs = configs
        this.camera = camera

        this.material = MIPMaterial()
        this.mesh = new Mesh(new BoxGeometry(1, 1, 1), this.material)

        // Some drivers keep the unsigned sampler active in unskipped variants.
        this.emptyDistanceMap = new Data3DTexture(new Uint8Array(1), 1, 1, 1)
        this.emptyDistanceMap.format = RedIntegerFormat
        this.emptyDistanceMap.internalFormat = 'R8UI'
        this.emptyDistanceMap.needsUpdate = true
    }

    start()
    {
        const { volumeMap } = this.computes
        this.mesh.scale.copy(volumeMap.size)

        const { defines, uniforms } = this.material
        defines.MAX_CELLS = volumeMap.dimensions.toArray().reduce((sum, size) => sum + size, -2)
        defines.MAX_TRACES_IN_CELL = 3
        defines.MAX_TRACES = defines.MAX_CELLS * (defines.MAX_TRACES_IN_CELL - 1)

        uniforms.u_textures.value.volume_map = volumeMap.texture
        const volume = uniforms.u_volume.value
        volume.dimensions.copy(volumeMap.dimensions)
        volume.spacing.copy(volumeMap.spacing)
        volume.spacing_normalized.copy(volumeMap.spacing).normalize()
        volume.inv_dimensions.fromArray(volume.dimensions.toArray().map(size => 1 / size))
        this.applyConfig()
    }

    update()
    {
        updateRaymarchUniforms(this)
    }

    change({ key })
    {
        if (key === 'colormap') this.setColormap()
        else this.applyConfig()
    }

    setColormap()
    {
        this.material.uniforms.u_shading.value.colormap = Configs.Colormaps.indexOf(this.configs.colormap)
    }

    applyConfig()
    {
        const { defines, uniforms } = this.material
        const configs = this.configs
        const map = this.computes.distanceMap

        defines.MARCHING_METHOD = Configs.MarchingMethods.indexOf(configs.marchingMethod)
        defines.SKIPPING_METHOD = Configs.SkippingMethods.indexOf(configs.skippingMethod)
        defines.DEBUG_ENABLED = Number(configs.debugEnabled)
        defines.DISTANCE_VARIATION = Configs.DistanceVariations.indexOf(configs.distanceVariation)
        defines.SKIPPING_ENABLED = Number(configs.skippingEnabled && Boolean(map?.matches(configs)))
        defines.BLOCK_SIZE = configs.blockSize
        defines.MAX_BLOCKS = map ? map.dimensions.x + map.dimensions.y + map.dimensions.z - 2 : 1
        defines.MAX_CELLS_IN_BLOCK = defines.BLOCK_SIZE * 3 - 2
        defines.MAX_TRACES_IN_BLOCK = defines.MAX_CELLS_IN_BLOCK * (defines.MAX_TRACES_IN_CELL - 1)
        uniforms.u_textures.value.distance_map = map?.texture ?? this.emptyDistanceMap
        uniforms.u_volume.value.block_size = defines.BLOCK_SIZE
        this.setColormap()
        this.material.needsUpdate = true
    }
}

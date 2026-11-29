import { BackSide, BoxGeometry, Data3DTexture, EdgesGeometry, GLSL3, LineBasicMaterial,
    LineSegments, Mesh, RedIntegerFormat, ShaderMaterial } from 'three'
import Experience from '../../Experience'
import Configs from '../../Configs'
import MIPMaterial from './MIPMaterial'
import { updateRaymarchUniforms } from './RaymarchUniforms'
import vertexShader from '../../../shaders/mip_viewer/vertex.glsl'
import candidateShader from '../../../shaders/mip_viewer/candidate_blocks.glsl'

export function setDefines(material, values)
{
    if (Object.entries(values).some(([name, value]) => material.defines[name] !== value))
    {
        Object.assign(material.defines, values)
        material.needsUpdate = true
    }
}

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
        this.volumeBox = new LineSegments(new EdgesGeometry(this.mesh.geometry), new LineBasicMaterial({
            color: '#b6c8d9', transparent: true, opacity: 0.75, depthTest: false, depthWrite: false,
        }))
        this.volumeBox.renderOrder = 2
        this.mesh.add(this.volumeBox)
        this.candidateBlocks = new Mesh(this.mesh.geometry, new ShaderMaterial({
            vertexShader, fragmentShader: candidateShader, glslVersion: GLSL3,
            uniforms: this.material.uniforms, side: BackSide, depthTest: false, depthWrite: false,
        }))
        this.candidateBlocks.renderOrder = 1
        this.mesh.add(this.candidateBlocks)

        // Some drivers keep the unsigned sampler active in unskipped variants.
        this.emptyDistanceMap = new Data3DTexture(new Uint8Array(1), 1, 1, 1)
        this.emptyDistanceMap.format = RedIntegerFormat
        this.emptyDistanceMap.internalFormat = 'R8UI'
        this.emptyDistanceMap.needsUpdate = true
    }

    start()
    {
        const { volumeMap } = this.computes
        this.setDisplaySpace()

        const { uniforms } = this.material
        uniforms.u_textures.value.volume_map = volumeMap.texture
        const volume = uniforms.u_volume.value
        volume.dimensions.copy(volumeMap.dimensions)
        volume.spacing.copy(volumeMap.spacing)
        volume.spacing_normalized.copy(volumeMap.spacing).normalize()
        volume.inv_dimensions.fromArray(volume.dimensions.toArray().map(size => 1 / size))
        this.applyConfig()
    }

    setDisplaySpace()
    {
        const { coordinateSpace } = this.configs
        const { dimensions, size } = this.computes.volumeMap
        const normalized = coordinateSpace === 'texture'
        this.mesh.position.setScalar(normalized ? 0.5 : 0)
        if (normalized) this.mesh.scale.setScalar(1)
        else this.mesh.scale.copy(coordinateSpace === 'grid' ? dimensions : size)
    }

    update()
    {
        const wasClipped = this.projectionClipped
        updateRaymarchUniforms(this)
        if (wasClipped !== this.projectionClipped) this.syncProjectionCoverage()
    }

    get projectionClipped()
    {
        return this.material.uniforms.u_ray.value.clip_near
    }

    syncProjectionCoverage()
    {
        setDefines(this.material, { SKIPPING_ENABLED: Number(this.skippingAvailable && !this.projectionClipped) })
        this.candidateBlocks.visible = this.hasCandidateMap && this.configs.candidateBlocksVisible && !this.projectionClipped
    }

    change({ key })
    {
        if (key === 'coordinateSpace')
        {
            const oldSize = this.mesh.scale.clone()
            this.setDisplaySpace()
            this.camera.changeSpace(oldSize, this.mesh.scale, this.mesh.position)
        }
        this.applyConfig()
    }

    setColormap()
    {
        this.material.uniforms.u_shading.value.colormap = Configs.Colormaps.indexOf(this.configs.colormap)
    }

    applyConfig()
    {
        const { uniforms } = this.material
        const configs = this.configs
        const current = this.computes.distanceMap
        const map = current?.matches(configs) ? current : null
        const { x, y, z } = this.computes.volumeMap.dimensions
        const maxCells = x + y + z - 2
        const maxCellsInBlock = configs.blockSize * 3 - 2
        const mapDefines = {
            BLOCK_SIZE: configs.blockSize,
            MAX_BLOCKS: map ? map.dimensions.x + map.dimensions.y + map.dimensions.z - 2 : 1,
            DISTANCE_VARIATION: Configs.DistanceVariations.indexOf(configs.distanceVariation),
        }
        setDefines(this.material, {
            ...mapDefines,
            MARCHING_METHOD: Configs.MarchingMethods.indexOf(configs.marchingMethod),
            DEBUG_ENABLED: Number(configs.debugEnabled),
            BERNSTEIN_ENABLED: Number(configs.bernsteinEnabled),
            VARIATION_ENABLED: Number(configs.variationEnabled),
            MAX_CELLS: maxCells,
            MAX_TRACES_IN_CELL: 3,
            MAX_TRACES: (configs.variationEnabled ? x + y + z : maxCells) * 2,
            MAX_CELLS_IN_BLOCK: maxCellsInBlock,
            // Uniform traces are spaced by the ray's L1 distance. A full block spans at most 3B.
            MAX_TRACES_IN_BLOCK: configs.blockSize * 6,
        })
        setDefines(this.candidateBlocks.material, mapDefines)
        this.hasCandidateMap = Boolean(map)
        this.skippingAvailable = this.hasCandidateMap && configs.skippingEnabled
        this.syncProjectionCoverage()
        this.material.visible = configs.projectionVisible
        this.volumeBox.visible = configs.volumeBoxVisible
        uniforms.u_textures.value.distance_map = map?.texture ?? this.emptyDistanceMap
        uniforms.u_volume.value.block_size = configs.blockSize
        if (map) uniforms.u_volume.value.blocked_dimensions.copy(map.dimensions)
        else uniforms.u_volume.value.blocked_dimensions.set(0, 0, 0)
        this.setColormap()
    }

    destroy()
    {
        this.mesh.geometry.dispose()
        this.material.dispose()
        this.candidateBlocks.material.dispose()
        this.volumeBox.geometry.dispose()
        this.volumeBox.material.dispose()
        this.emptyDistanceMap.dispose()
    }
}

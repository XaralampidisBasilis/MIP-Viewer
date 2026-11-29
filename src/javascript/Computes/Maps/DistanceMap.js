import { buildDistanceMapsPackedTexture } from '../Programs/ComputePackedDistanceTexture'

export default class DistanceMap
{
    constructor({ errorTolerance, blockSize, distanceVariation, shadowMapMethod, shadowMapImplementation = 'fused' })
    {
        this.errorTolerance = errorTolerance
        this.blockSize = blockSize
        this.distanceVariation = distanceVariation
        this.shadowMapMethod = shadowMapMethod
        this.shadowMapImplementation = shadowMapImplementation
    }

    matches(settings)
    {
        return this.errorTolerance === settings.errorTolerance && this.blockSize === settings.blockSize &&
            this.distanceVariation === settings.distanceVariation && this.shadowMapMethod === settings.shadowMapMethod &&
            this.shadowMapImplementation === (settings.shadowMapImplementation ?? 'fused')
    }

    async computeTexture(volume, progress)
    {
        const result = await buildDistanceMapsPackedTexture(
            volume, 'unidirectional', this.errorTolerance, this.blockSize, this.distanceVariation,
            this.shadowMapMethod, progress, this.shadowMapImplementation,
        )
        this.texture = result.texture
        this.dimensions = result.dimensions
        this.buildMilliseconds = result.buildMilliseconds
    }

    dispose()
    {
        this.texture?.dispose()
    }
}

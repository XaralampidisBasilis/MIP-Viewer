import { buildDistanceMapsPackedTexture } from '../Programs/ComputePackedDistanceTexture'

export default class DistanceMap
{
    constructor({ errorTolerance, blockSize, distanceVariation, shadowMapMethod })
    {
        this.errorTolerance = errorTolerance
        this.blockSize = blockSize
        this.distanceVariation = distanceVariation
        this.shadowMapMethod = shadowMapMethod
    }

    matches(settings)
    {
        return this.errorTolerance === settings.errorTolerance && this.blockSize === settings.blockSize &&
            this.distanceVariation === settings.distanceVariation && this.shadowMapMethod === settings.shadowMapMethod
    }

    async computeTexture(volume, progress)
    {
        const result = await buildDistanceMapsPackedTexture(
            volume, 'unidirectional', this.errorTolerance, this.blockSize, this.distanceVariation,
            this.shadowMapMethod, progress,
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

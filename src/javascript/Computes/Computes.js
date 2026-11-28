import * as tf from '@tensorflow/tfjs'
import Experience from '../Experience'
import VolumeMap from './Maps/VolumeMap'
import DistanceMap from './Maps/DistanceMap'

export default class Computes
{
    static instance = null

    constructor()
    {
        if (Computes.instance) return Computes.instance
        Computes.instance = this
        this.configs = new Experience().configs
    }

    get volumeMap() { return this.current?.volumeMap }
    get distanceMap() { return this.current?.distanceMap }

    async prepare(volume, scale, local, stage, progress)
    {
        const volumeMap = new VolumeMap()
        const maps = { volumeMap, distanceMap: null }

        try
        {
            await stage('Normalizing volume')
            tf.tidy(() => {
                volumeMap.computeTensor(volume, scale, local)
                tf.keep(volumeMap.tensor)
            })

            if (this.configs.skippingEnabled)
            {
                await stage('Building acceleration map')
                maps.distanceMap = await this.buildAcceleration(volumeMap.tensor, this.configs, progress)
            }

            await stage('Preparing volume texture')
            volumeMap.computeTexture()
            return maps
        }
        catch (error)
        {
            this.dispose(maps)
            throw error
        }
        finally
        {
            volumeMap.tensor?.dispose()
            volumeMap.tensor = null
        }
    }

    async buildAcceleration(tensor, settings, progress)
    {
        const map = new DistanceMap(settings)
        await map.computeTexture(tensor, progress)
        return map
    }

    async rebuildAcceleration(settings, progress)
    {
        const start = performance.now()
        const tensor = this.volumeMap.tensorFromTexture()
        const tensorMilliseconds = performance.now() - start
        try
        {
            const map = await this.buildAcceleration(tensor, settings, progress)
            map.buildMilliseconds += tensorMilliseconds
            return map
        }
        finally
        {
            tensor.dispose()
        }
    }

    dispose(maps)
    {
        maps?.volumeMap?.dispose()
        maps?.distanceMap?.dispose()
    }
}

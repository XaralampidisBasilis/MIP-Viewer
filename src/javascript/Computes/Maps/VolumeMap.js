import * as THREE from 'three'
import * as tf from '@tensorflow/tfjs'
import { resizeTrilinear } from '../Programs/resizeTrillinear'
import { map3d } from '../Programs/map3d'
import { fromHalfFloat, toHalfFloat } from '../../Utils/DataUtils'

function normalizeLocal(volume)
{
    let min = Infinity
    let max = -Infinity
    for (const value of volume.data)
    {
        if (!Number.isFinite(value)) continue
        min = Math.min(min, value)
        max = Math.max(max, value)
    }

    if (min === Infinity) throw new Error('The scan has no finite voxel intensities.')
    const data = new Float32Array(volume.data.length)
    if (min === max) return data

    // Normalize before upload so wide integer and float inputs fit the half-float backend.
    // Positive NIfTI scaling cancels during normalization. A negative slope reverses it.
    const scale = Math.max(Math.abs(min), Math.abs(max))
    const low = min / scale
    const span = max / scale - low
    const reversed = volume.header.scl_slope < 0
    for (let index = 0; index < data.length; index++)
    {
        const value = volume.data[index]
        if (Number.isFinite(value))
        {
            const normalized = (value / scale - low) / span
            data[index] = reversed ? 1 - normalized : normalized
        }
    }
    return data
}

export default class VolumeMap
{
    computeTensor(volume, scale, local)
    {
        this.sourceDimensions = volume.dimensions
        this.patientOrientation = volume.patientOrientation
        this.dimensions = new THREE.Vector3().fromArray(volume.dimensions)
        this.spacing = new THREE.Vector3().fromArray(volume.spacing)
        this.size = new THREE.Vector3().fromArray(volume.size)
        const shape = [...volume.dimensions].reverse()
        const data = local ? normalizeLocal(volume) : new Float32Array(volume.data)
        let tensor = tf.tensor3d(data, shape)

        // Keep the bundled scan's original normalization and high-detail resampling.
        if (!local)
        {
            const min = tf.min(tensor).arraySync()
            const max = tf.max(tensor).arraySync()
            const normalized = min === max ? tf.zeros(shape) : map3d(tensor, min, max)
            tensor.dispose()
            tensor = normalized
        }

        if (scale < 1)
        {
            const newShape = shape.map(size => Math.ceil(scale * size))
            const resized = resizeTrilinear(tensor, newShape, false, true)
            tensor.dispose()
            tensor = resized
            const dimensions = [...newShape].reverse()
            this.dimensions.fromArray(dimensions)
            this.spacing.fromArray(volume.spacing.map((step, axis) => step * volume.dimensions[axis] / dimensions[axis]))
        }

        this.tensor = tensor
    }

    computeTexture()
    {
        const data = this.tensor.dataSync()
        let half
        if (typeof Float16Array === 'function')
        {
            half = new Uint16Array(new Float16Array(data).buffer)
        }
        else
        {
            half = new Uint16Array(data.length)
            for (let index = 0; index < data.length; index++) half[index] = toHalfFloat(data[index])
        }

        this.texture = new THREE.Data3DTexture(half, ...this.dimensions)
        this.texture.format = THREE.RedFormat
        this.texture.type = THREE.HalfFloatType
        this.texture.internalFormat = 'R16F'
        this.texture.minFilter = THREE.LinearFilter
        this.texture.magFilter = THREE.LinearFilter
        this.texture.generateMipmaps = false
        this.texture.needsUpdate = true
        this.texture.unpackAlignment = 2
    }

    tensorFromTexture()
    {
        // Reuse the resident volume's normalized samples for acceleration-only rebuilds.
        const half = this.texture.image.data
        const data = typeof Float16Array === 'function'
            ? new Float32Array(new Float16Array(half.buffer, half.byteOffset, half.length))
            : Float32Array.from(half, fromHalfFloat)
        const { x, y, z } = this.dimensions
        return tf.tensor3d(data, [z, y, x])
    }

    dispose()
    {
        this.texture?.dispose()
    }
}

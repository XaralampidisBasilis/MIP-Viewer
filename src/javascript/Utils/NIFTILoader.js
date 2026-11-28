import { FileLoader, Loader } from 'three'
import * as nifti from 'nifti-reader-js'

const voxelTypes = {
    [nifti.NIFTI1.TYPE_UINT8]: Uint8Array,
    [nifti.NIFTI1.TYPE_INT8]: Int8Array,
    [nifti.NIFTI1.TYPE_INT16]: Int16Array,
    [nifti.NIFTI1.TYPE_UINT16]: Uint16Array,
    [nifti.NIFTI1.TYPE_INT32]: Int32Array,
    [nifti.NIFTI1.TYPE_UINT32]: Uint32Array,
    [nifti.NIFTI1.TYPE_FLOAT32]: Float32Array,
    [nifti.NIFTI1.TYPE_FLOAT64]: Float64Array,
}

const littleEndian = new Uint8Array(new Uint16Array([1]).buffer)[0] === 1
const metersPerUnit = { Meters: 1, Millimeters: 1e-3, Microns: 1e-6 }

class NIFTILoader extends Loader
{
    fileLoader()
    {
        const loader = new FileLoader(this.manager)
        loader.setPath(this.path)
        loader.setResponseType('arraybuffer')
        loader.setRequestHeader(this.requestHeader)
        loader.setWithCredentials(this.withCredentials)
        return loader
    }

    loadBuffer(url, onProgress)
    {
        return this.fileLoader().loadAsync(url, onProgress)
    }

    load(url, onLoad, onProgress, onError)
    {
        this.loadBuffer(url, onProgress)
            .then(data => onLoad(this.parse(data)))
            .catch(error => {
                if (onError) onError(error)
                else console.error(error)
            })
    }

    parse(data)
    {
        const signature = new Uint8Array(data, 0, Math.min(2, data.byteLength))
        if (signature[0] === 0x1f && signature[1] === 0x8b) data = nifti.decompress(data)
        if (!nifti.isNIFTI(data)) throw new Error('The selected data is not a single-file NIfTI image.')

        const header = nifti.readHeader(data)
        const dimensions = header.dims.slice(1, 4)
        if (header.dims[0] < 3 || header.dims[0] > 7 ||
            header.dims.slice(4, header.dims[0] + 1).some(size => size !== 1) ||
            dimensions.some(size => !Number.isSafeInteger(size) || size < 1))
            throw new Error('Choose a single 3D volume with valid dimensions.')

        const Type = voxelTypes[header.datatypeCode]
        if (!Type || header.numBitsPerVoxel !== 8 * Type.BYTES_PER_ELEMENT)
            throw new Error('Choose a scalar 8-, 16-, or 32-bit integer or 32- or 64-bit float volume.')

        const bytesPerVoxel = Type.BYTES_PER_ELEMENT
        const imageSize = dimensions.reduce((count, size) => count * size, bytesPerVoxel)
        const offset = header.vox_offset
        const minimumOffset = nifti.isNIFTI2(data) ? 544 : 352
        if (!Number.isSafeInteger(offset) || offset < minimumOffset ||
            !Number.isSafeInteger(imageSize) || imageSize > data.byteLength - offset)
            throw new Error('The NIfTI voxel data is incomplete or invalid.')

        const units = header.getUnitsCodeString(nifti.NIFTI1.SPATIAL_UNITS_MASK & header.xyzt_units)
        const spacing = header.pixDims.slice(1, 4).map(step => step * (metersPerUnit[units] ?? 1e-3))
        const size = dimensions.map((length, axis) => length * spacing[axis])
        if (spacing.some(step => !Number.isFinite(step) || step <= 0) || size.some(length => !Number.isFinite(length)))
            throw new Error('The NIfTI header has invalid voxel spacing.')

        // Typed arrays use host endianness. Swap a copy only when the header differs.
        let image = data
        let imageOffset = offset
        if (offset % bytesPerVoxel || (bytesPerVoxel > 1 && header.littleEndian !== littleEndian))
        {
            image = data.slice(offset, offset + imageSize)
            imageOffset = 0
            if (header.littleEndian !== littleEndian)
            {
                const bytes = new Uint8Array(image)
                for (let index = 0; index < imageSize; index += bytesPerVoxel)
                {
                    for (let byte = 0; byte < bytesPerVoxel / 2; byte++)
                    {
                        const left = index + byte
                        const right = index + bytesPerVoxel - 1 - byte
                        const value = bytes[left]
                        bytes[left] = bytes[right]
                        bytes[right] = value
                    }
                }
            }
        }

        return { header, data: new Type(image, imageOffset, imageSize / bytesPerVoxel), dimensions, spacing, size }
    }
}

export { NIFTILoader }

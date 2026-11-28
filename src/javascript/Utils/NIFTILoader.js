import { FileLoader, Loader, Matrix3, Matrix4, Quaternion } from 'three'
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
const metersPerUnit = {
    [nifti.NIFTI1.UNITS_METER]: 1,
    [nifti.NIFTI1.UNITS_MM]: 1e-3,
    [nifti.NIFTI1.UNITS_MICRON]: 1e-6,
}
const agreement = Math.cos(2 * Math.PI / 180)

function orthogonalFactor(basis)
{
    // The polar factor removes scale and shear without changing handedness.
    const inverseTranspose = new Matrix3()
    for (let iteration = 0; iteration < 24; iteration++)
    {
        inverseTranspose.copy(basis).invert().transpose()
        let change = 0
        for (let i = 0; i < 9; i++)
        {
            const current = basis.elements[i]
            const next = (current + inverseTranspose.elements[i]) * 0.5
            basis.elements[i] = next
            change = Math.max(change, Math.abs(next - current))
        }
        if (change < 1e-12) break
    }
    return basis
}

function patientOrientation(header, data, wide)
{
    const toGrid = rows =>
    {
        if (!rows.slice(0, 3).flat().every(Number.isFinite)) return null
        const entries = rows.slice(0, 3).flatMap(row => row.slice(0, 3)
            .map((value, axis) => value / header.pixDims[axis + 1]))
        const scale = Math.max(...entries.map(Math.abs))
        if (!Number.isFinite(scale) || scale === 0) return null
        const basis = new Matrix3().set(...entries.map(value => value / scale))
        return Math.abs(basis.determinant()) > 1e-6 ? orthogonalFactor(basis) : null
    }

    let sform = null
    if (header.sform_code > 0)
    {
        const view = new DataView(data)
        const start = wide ? 400 : 280
        const stride = wide ? 8 : 4
        const read = wide ? view.getFloat64.bind(view) : view.getFloat32.bind(view)
        sform = toGrid([0, 1, 2].map(row => [0, 1, 2, 3].map(column =>
            read(start + (row * 4 + column) * stride, header.littleEndian))))
    }

    let qform = null
    if (header.qform_code > 0)
    {
        const { quatern_b: b, quatern_c: c, quatern_d: d, qoffset_x, qoffset_y, qoffset_z } = header
        const qfac = header.pixDims[0]
        const squaredLength = b * b + c * c + d * d
        if (squaredLength <= 1.000002 && [-1, 0, 1].includes(qfac) && [qoffset_x, qoffset_y, qoffset_z].every(Number.isFinite))
        {
            const a = Math.sqrt(Math.max(0, 1 - squaredLength))
            const rotation = new Quaternion(b, c, d, a).normalize()
            qform = new Matrix3().setFromMatrix4(new Matrix4().makeRotationFromQuaternion(rotation))
            if (qfac === -1)
                for (let i = 6; i < 9; i++) qform.elements[i] *= -1
        }
    }

    if (sform && qform)
    {
        if (Math.sign(sform.determinant()) !== Math.sign(qform.determinant())) return null
        // Transforms into different reference spaces can legitimately differ in orientation.
        if (header.sform_code === header.qform_code)
        {
            const relative = sform.clone().transpose().multiply(qform).elements
            if ([relative[0], relative[4], relative[8]].some(cosine => cosine < agreement)) return null
        }
    }
    return header.qform_code === 1 && header.sform_code !== 1 ? qform ?? sform : sform ?? qform
}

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
        if (data.byteLength < 352) throw new Error('The NIfTI file is empty or incomplete.')
        if (!nifti.isNIFTI(data)) throw new Error('The selected data is not a single-file NIfTI image.')

        const wide = nifti.isNIFTI2(data)
        if (wide && data.byteLength < 544) throw new Error('The NIfTI file has an incomplete header.')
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
        const minimumOffset = wide ? 544 : 352
        if (!Number.isSafeInteger(offset) || offset < minimumOffset ||
            !Number.isSafeInteger(imageSize) || imageSize > data.byteLength - offset)
            throw new Error('The NIfTI voxel data is incomplete or invalid.')

        const units = nifti.NIFTI1.SPATIAL_UNITS_MASK & header.xyzt_units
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

        return {
            header, data: new Type(image, imageOffset, imageSize / bytesPerVoxel), dimensions, spacing, size,
            patientOrientation: patientOrientation(header, data, wide),
        }
    }
}

export { NIFTILoader }

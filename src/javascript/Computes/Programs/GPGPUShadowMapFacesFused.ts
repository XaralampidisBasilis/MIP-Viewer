import * as tf from '@tensorflow/tfjs'
import * as su from '../../Utils/ShadowMapUtils'
import { type GPGPUProgram, type MathBackendWebGL } from '@tensorflow/tfjs-backend-webgl'
import { type Axis, type Octant } from '../../Utils/ShadowMapUtils'
import {
    ComputeFaceMinValuesProgram, ComputeFaceMaxValuesProgram,
    PropagateFaceMinmaxValuesProgram, runWebGLProgram,
} from './GPGPUShadowMapFaces'
import { StackSlicesPackedProgram } from './stack3dPacked'
import { stack3dBlocks } from './stack3d'
import { minPool3d } from './pool3d'

const SLICE_BATCH_SIZE = 8

type SliceBatch = {
    minima: ComputeFaceMinValuesProgram
    maxima: ComputeFaceMaxValuesProgram
    stack: StackSlicesPackedProgram
}

/** The extrema shaders sample scalar voxels. Reuse one unpacked input for both sweeps. */
function unpackVolume(volume: tf.Tensor3D): tf.Tensor3D
{
    const backend = tf.backend() as MathBackendWebGL
    if (!backend.texData.get(volume.dataId).isPacked) return volume

    const info = backend.unpackTensor(volume)
    return tf.engine().makeTensorFromTensorInfo(info) as tf.Tensor3D
}

/** A block is shadowed when every in-bounds cell is shadowed in either sweep. */
class ComputeBlockShadowsProgram implements GPGPUProgram
{
    variableNames = ['A', 'B']
    packedInputs = false
    packedOutput = false
    outputShape: number[]
    userCode: string

    constructor(shape: [number, number, number], blockSize: number)
    {
        this.outputShape = shape.map(size => Math.ceil(size / blockSize))
        this.userCode = `
        void main()
        {
            ivec3 first = getOutputCoords() * ${blockSize};
            ivec3 end = min(first + ${blockSize}, ivec3(${shape.join(', ')}));

            for (int d = first.x; d < end.x; ++d)
            for (int h = first.y; h < end.y; ++h)
            for (int w = first.z; w < end.z; ++w)
            {
                if (max(getA(d, h, w), getB(d, h, w)) < 0.5)
                {
                    setOutput(0.0);
                    return;
                }
            }
            setOutput(1.0);
        }`
    }
}

/**
 * RGB carries the propagated face bounds. Assemble the alpha flags in small
 * batches and keep the final packed slice for the next propagation step.
 */
function computeSweptCellShadows(
    volume: tf.Tensor3D,
    dominantAxis: Axis,
    directionOctant: Octant,
    tolerance: number,
    verbose: boolean,
    forwardCellShadows?: tf.Tensor3D,
): tf.Tensor3D
{
    return tf.tidy(() => {
        const dimension = su.axisToDimension(dominantAxis)
        const backwards = su.getOctantSign(directionOctant, dominantAxis) === '-'
        const [depth, height, width] = volume.shape
        const cellShape: [number, number, number] = [depth + 1, height + 1, width + 1]
        const count = cellShape[dimension]
        const first = backwards ? count - 1 : 0
        cellShape[dimension] = 1

        const propagate = new PropagateFaceMinmaxValuesProgram([...cellShape, 2, 2], dominantAxis, directionOctant, true)
        const minInputs = forwardCellShadows ? [volume, forwardCellShadows] : [volume]
        const maxInputs = [volume]
        const hollow = Boolean(forwardCellShadows)
        const seed = new ComputeFaceMinValuesProgram(volume.shape, dominantAxis, directionOctant, hollow, 1)
        let previous = runWebGLProgram(seed, minInputs, 'float32', [[first]], true)
        // The entry plane has no incoming bounds.
        const blocks: tf.Tensor[] = [tf.zeros(cellShape, 'bool')]
        let batch: SliceBatch | undefined

        for (let offset = 1; offset < count; offset += SLICE_BATCH_SIZE)
        {
            const sliceCount = Math.min(SLICE_BATCH_SIZE, count - offset)
            const start = backwards ? count - offset - sliceCount : offset
            if (!batch || batch.stack.outputShape[dimension] !== sliceCount)
            {
                const blockShape = [...cellShape]
                blockShape[dimension] = sliceCount
                batch = {
                    minima: new ComputeFaceMinValuesProgram(volume.shape, dominantAxis, directionOctant, hollow, sliceCount),
                    maxima: new ComputeFaceMaxValuesProgram(volume.shape, dominantAxis, directionOctant, sliceCount),
                    stack: new StackSlicesPackedProgram(blockShape, sliceCount, dimension, true),
                }
            }
            const faceMinValues = runWebGLProgram(batch.minima, minInputs, 'float32', [[start]], true)
            const faceMaxValues = runWebGLProgram(batch.maxima, maxInputs, 'float32', [[start]], true)
            const slices: tf.Tensor[] = []
            const entry = previous

            for (let i = 0; i < sliceCount; i++)
            {
                const slice = backwards ? sliceCount - i - 1 : i
                previous = runWebGLProgram(propagate, [faceMinValues, previous, faceMaxValues], 'float32', [[slice], [tolerance]], true)
                slices[slice] = previous
            }

            tf.dispose([entry, faceMinValues, faceMaxValues])
            blocks.push(runWebGLProgram(batch.stack, slices, 'bool', [], true))
            tf.dispose(backwards ? slices.slice(1) : slices.slice(0, -1))
        }

        previous.dispose()
        const cellShadows = stack3dBlocks(backwards ? blocks.reverse() : blocks, dimension) as tf.Tensor3D
        if (verbose) console.log('cellShadows', tf.tidy(() => cellShadows.mean().dataSync()))

        return cellShadows
    })
}

export function computeUnidirectionalShadowMap(
    volume: tf.Tensor3D,
    dominantAxis: Axis,
    directionOctant: Octant,
    errorTolerance: number,
    blockSize: number,
    verbose: boolean = false,
): tf.Tensor3D
{
    return tf.tidy(() => {
        const cellShadows = computeSweptCellShadows(unpackVolume(volume), dominantAxis, directionOctant, errorTolerance, verbose)
        return blockSize === 1 ? cellShadows : minPool3d(cellShadows, blockSize, blockSize, 0, 'ceil')
    })
}

export function computeBidirectionalShadowMap(
    volume: tf.Tensor3D,
    dominantAxis: Axis,
    directionOctant: Octant,
    errorTolerance: number,
    blockSize: number,
    verbose: boolean = false,
): tf.Tensor3D
{
    return tf.tidy(() => {
        const input = unpackVolume(volume)
        const forwardCellShadows = computeSweptCellShadows(input, dominantAxis, directionOctant, errorTolerance, verbose)
        const backwardOctant = su.reverseOctant(directionOctant)
        const backwardCellShadows = computeSweptCellShadows(
            input, dominantAxis, backwardOctant, errorTolerance, verbose, forwardCellShadows,
        )

        const program = new ComputeBlockShadowsProgram(forwardCellShadows.shape, blockSize)
        return runWebGLProgram(program, [forwardCellShadows, backwardCellShadows], 'bool') as tf.Tensor3D
    })
}

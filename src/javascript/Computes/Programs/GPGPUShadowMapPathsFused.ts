
/**
 * Packed directional shadow-map preprocessing for MIP distance maps.
 *
 * This is the vec4-lane version of GPGPUShadowMapPaths.ts. Instead of computing
 * one octant at a time, each tensor element stores four related ray classes in
 * RGBA lanes. The `sign` argument selects the dominant-axis direction; the lanes
 * carry the four transverse octants for that direction.
 *
 * TensorFlow tensors are shaped/indexed as [z, y, x], while the GLSL snippets
 * use ivec3(x, y, z). Offset helpers therefore work in z/y/x internally, then
 * emit x/y/z GLSL constructor arguments.
 *
 * Masks use 1 for rejected cells and 0 for cells that may still contribute to
 * the MIP. Input volumes are expected to be normalized and non-negative.
 */

import * as tf from '@tensorflow/tfjs'
import * as su from '../../Utils/ShadowMapUtils'
import * as DistanceUtils from './GPGPUDistanceMapFused'
import { GPGPUProgram } from '@tensorflow/tfjs-backend-webgl'
import { MathBackendWebGL } from '@tensorflow/tfjs-backend-webgl'
import { stack3dBlocks } from './stack3d'
import { stack3dPacked, stack3dPackedBlocks } from './stack3dPacked'
import { minPool3dPacked } from './pool3dPacked'
import { type Sign, type Octant, type Axis } from '../../Utils/ShadowMapUtils'

/**
 * Returns the RGBA lane order for the four octants sharing one dominant-axis
 * sign. The same layout is used by the packed shadow and distance programs.
 */
export function octantsLayoutFromSignAxis(sign: Sign, axis: Axis): [Octant, Octant, Octant, Octant]
{
    const OCTANTS_LAYOUT_FROM_SIGN_AXIS: Record<string, [Octant, Octant, Octant, Octant]> = 
    {
        "+x" : ['+++', '+-+', '++-', '+--'] , "-x" : ['---', '-+-', '--+', '-++'] ,
        "+y" : ['+++', '-++', '++-', '-+-'] , "-y" : ['---', '+--', '--+', '+-+'] ,
        "+z" : ['+++', '+-+', '-++', '--+'] , "-z" : ['---', '-+-', '+--', '++-'] ,
    }

    const key = `${sign}${axis}`
    const octants = OCTANTS_LAYOUT_FROM_SIGN_AXIS[key]

    return [...octants] as [Octant, Octant, Octant, Octant]
}

/**
 * Extracts one scalar octant map from the packed [D, H, W, 2, 2] tensor.
 */
export function extractTensorFromAxisOctant(
    tensor: tf.Tensor5D,
    dominantAxis: Axis,
    directionOctant: Octant,
): tf.Tensor3D
{
    const dominantSign = su.getOctantSign(directionOctant, dominantAxis)
    const octants = octantsLayoutFromSignAxis(dominantSign, dominantAxis)

    const index = octants.findIndex((octant) => octant === directionOctant)
    if (tf.getBackend() === 'webgl')
    {
        const [depth, height, width] = tensor.shape
        const program = new ExtractShadowMapProgram([depth, height, width])
        return runWebGLProgram(program, [tensor], tensor.dtype, [[index]], true) as tf.Tensor3D
    }

    const row = Math.floor(index / 2);
    const col = index % 2;

    return tf.tidy(() => tensor.slice([0, 0, 0, row, col], [-1, -1, -1, 1, 1]).squeeze([3, 4]))
}

/**
 * Emits GLSL ivec3 constructor arguments from an internal [z, y, x] tuple.
 */
function xyz(zyx: [number, number, number]): string
{
    return [zyx[2], zyx[1], zyx[0]].join(', ')
}

/**
 * Converts a canonical vertex-neighbor offset into physical tensor space.
 * Reversed axes flip offset signs because voxel addresses move across the grid.
 */
function vertexOffset(
    x: number,
    y: number,
    z: number,
    dominantAxis: Axis,
    dominantSign: Sign,
): string
{
    const octant = `${dominantSign}${dominantSign}${dominantSign}` as Octant

    const { permute, reverse } = su.dominantAxisOctantToPermuteReverse(dominantAxis, octant)

    const zyx = su.applyPermutation([z, y, x], permute)

    for (const dimension of reverse) zyx[dimension] = -zyx[dimension]

    return xyz(zyx)
}

/**
 * Converts a canonical propagation offset for already-unstacked slices. Movement
 * along the sweep axis is removed because the previous sweep slice is supplied
 * as a separate input tensor.
 */
function sliceOffset(
    x: number,
    y: number,
    z: number,
    dominantAxis: Axis,
    dominantSign: Sign,
): string
{
    const octant = `${dominantSign}${dominantSign}${dominantSign}` as Octant

    const { permute, reverse } = su.dominantAxisOctantToPermuteReverse(dominantAxis, octant)

    const zyx = su.applyPermutation([z, y, x], permute)

    for (const dimension of reverse) zyx[dimension] = -zyx[dimension]

    zyx[permute[0]] = 0

    return xyz(zyx)
}

/**
 * Converts a canonical cell-corner offset. Reversal mirrors a unit-cell corner,
 * so 0 becomes 1 and 1 becomes 0 instead of changing the sign.
 */
function cellOffset(
    x: number,
    y: number,
    z: number,
    dominantAxis: Axis,
    dominantSign: Sign,
): string
{
    const octant = `${dominantSign}${dominantSign}${dominantSign}` as Octant

    const { permute, reverse } = su.dominantAxisOctantToPermuteReverse(dominantAxis, octant)

    const zyx = su.applyPermutation([z, y, x], permute)

    for (const dimension of reverse) zyx[dimension] = 1 - zyx[dimension]

    return xyz(zyx)
}

/**
 * Logs the mean over spatial axes without downloading the full tensor.
 */
function logMean3d(name: string, tensor: tf.Tensor): void
{
    console.log(name, tf.tidy(() => tensor.mean([0,1,2]).dataSync()))
}

/**
 * Runs a custom WebGL program and wraps the backend TensorInfo as a Tensor.
 */
function runWebGLProgram(
    program: GPGPUProgram,
    inputs: tf.Tensor[],
    dtype?: tf.DataType,
    uniforms?: number[][],
    preventEagerUnpackingOfOutput?: boolean
): tf.Tensor
{
    const backend = tf.backend() as MathBackendWebGL
    const info = backend.compileAndRun(program, inputs, dtype, uniforms, preventEagerUnpackingOfOutput)
    return tf.engine().makeTensorFromTensorInfo(info)
}

class ExtractShadowMapProgram implements GPGPUProgram
{
    variableNames = ['A']
    packedInputs = true
    packedOutput = false
    customUniforms = [{ name: 'lane', type: 'int' as const }]
    outputShape: [number, number, number]
    userCode = `
        void main()
        {
            ivec3 coords = getOutputCoords();
            vec4 values = getA(coords.x, coords.y, coords.z, 0, 0);
            setOutput(values[lane]);
        }
        `

    constructor(shape: [number, number, number])
    {
        this.outputShape = shape
    }
}

/**
 * Pads the source lattice in TFJS's spatial 2x2 layout so each vertex value
 * can be shared by all four directions.
 */
class ComputeVertexValuesProgram implements GPGPUProgram
{
    variableNames = ['A']
    outputShape: [number, number, number]
    userCode: string
    packedInputs = false
    packedOutput = true

    constructor(shape: [number, number, number]) 
    {
        const [depth, height, width] = shape

        this.outputShape = [depth + 2, height + 2, width + 2]
        this.userCode = `
        const ivec3 minCoords = ivec3(0);
        const ivec3 maxCoords = ivec3(${width - 1}, ${height - 1}, ${depth - 1});

        ivec3 outputCoords()
        {
            ivec3 vertexCoords = getOutputCoords();
            return ivec3(vertexCoords.z, vertexCoords.y, vertexCoords.x);
        }

        float voxelValueAt(ivec3 voxelCoords)
        {
            voxelCoords = clamp(voxelCoords, minCoords, maxCoords);
            return getA(voxelCoords.z, voxelCoords.y, voxelCoords.x);
        }

        float vertexValueAt(ivec3 vertexCoords)
        {
            ivec3 voxelCoords = vertexCoords - 1;
            return voxelValueAt(voxelCoords);
        }

        void main()
        {
            ivec3 vertexCoords = outputCoords();
            bool xEdge = vertexCoords.x >= ${width + 1};
            bool yEdge = vertexCoords.y >= ${height + 1};
            setOutput(vec4(
                vertexValueAt(vertexCoords),
                xEdge ? 0.0 : vertexValueAt(vertexCoords + ivec3(1, 0, 0)),
                yEdge ? 0.0 : vertexValueAt(vertexCoords + ivec3(0, 1, 0)),
                xEdge || yEdge ? 0.0 : vertexValueAt(vertexCoords + ivec3(1, 1, 0))
            ));
        }
        `
    }
}

/**
 * Propagates and classifies four octants in one sweep step. A supplies the
 * padded source values, B the previous slice's signed bounds, and C the
 * forward cell flags during the reverse sweep.
 */
class PropagateVertexShadowsProgram implements GPGPUProgram
{
    variableNames = ['A', 'B']
    outputShape: [number, number, number, 2, 2]
    userCode: string
    packedInputs = true
    packedOutput = true
    customUniforms = [{ name: 'slice', type: 'int' as const }, { name: 'tolerance', type: 'float' as const }]

    constructor(
        sliceShape: [number, number, number, 2, 2],
        vertexShape: [number, number, number],
        dominantAxis: Axis,
        dominantSign: Sign,
        first: number,
        hollow: boolean,
    ) {
        const [depth, height, width, ] = sliceShape
        const [vertexDepth, vertexHeight, vertexWidth] = vertexShape
        const octants = octantsLayoutFromSignAxis(dominantSign, dominantAxis)
        const { permute } = su.dominantAxisOctantToPermuteReverse(dominantAxis, octants[0])
        const axes = ['z', 'y', 'x']
        const transverseEntry = octants.map(octant => permute.slice(1).map(dimension => {
            const entry = su.getOctantSign(octant, dimension) === '-' ? sliceShape[dimension] - 1 : 0
            return `sliceCoords.${axes[dimension]} == ${entry}`
        }).join(' || ')).join(',\n                ')

        if (hollow) this.variableNames.push('C')

        this.outputShape = sliceShape
        this.userCode = `
        const float SHADOWED_ZERO = -2.0;
        const ivec3 minCoords = ivec3(0);
        const ivec3 maxCoords = ivec3(${width - 1}, ${height - 1}, ${depth - 1});

        ${hollow ? `
        uint cellShadowBitsAt(ivec3 cellCoords)
        {
            const ivec3 maxCellCoords = ivec3(${vertexWidth - 2}, ${vertexHeight - 2}, ${vertexDepth - 2});
            cellCoords = clamp(cellCoords, minCoords, maxCellCoords);
            vec4 values = getC(cellCoords.z, cellCoords.y, cellCoords.x);
            return uint(getChannel(values, vec2(cellCoords.y, cellCoords.x)));
        }

        bvec4 computeVertexHoles(ivec3 vertexCoords)
        {
            return bvec4(
                (cellShadowBitsAt(vertexCoords - ivec3(${cellOffset(0, 0, 0, dominantAxis, dominantSign)})) & 1u) != 0u,
                (cellShadowBitsAt(vertexCoords - ivec3(${cellOffset(0, 1, 0, dominantAxis, dominantSign)})) & 2u) != 0u,
                (cellShadowBitsAt(vertexCoords - ivec3(${cellOffset(1, 0, 0, dominantAxis, dominantSign)})) & 4u) != 0u,
                (cellShadowBitsAt(vertexCoords - ivec3(${cellOffset(1, 1, 0, dominantAxis, dominantSign)})) & 8u) != 0u
            );
        }
        ` : ''}

        ivec3 outputCoords()
        {
            ivec5 sliceCoords = getOutputCoords();
            return ivec3(sliceCoords.z, sliceCoords.y, sliceCoords.x);
        }

        vec4 currentSliceAt(ivec3 sliceCoords)
        {
            sliceCoords.${dominantAxis} = slice;
            vec4 values = getA(sliceCoords.z, sliceCoords.y, sliceCoords.x);
            vec4 current = vec4(getChannel(values, vec2(sliceCoords.y, sliceCoords.x)));
            ${hollow ? 'return mix(current, vec4(0.0), computeVertexHoles(sliceCoords));' : 'return current;'}
        }

        vec4 previousSliceAt(ivec3 sliceCoords)
        {            
            sliceCoords = clamp(sliceCoords, minCoords, maxCoords);
            vec4 values = getB(sliceCoords.z, sliceCoords.y, sliceCoords.x, 0, 0);
            return mix(abs(values), vec4(0.0), equal(values, vec4(SHADOWED_ZERO)));
        }

        float min4(float a, float b, float c, float d)
        {
            return min(min(min(a, b), c), d);
        }

        vec4 computeVertexShadows(ivec3 sliceCoords)
        {
            vec4 v111 = currentSliceAt(sliceCoords);
            if (slice == ${first}) return v111;

            vec4 v000 = previousSliceAt(sliceCoords + ivec3(${sliceOffset(-1, -1, -1, dominantAxis, dominantSign)}));
            vec4 v100 = previousSliceAt(sliceCoords + ivec3(${sliceOffset( 0, -1, -1, dominantAxis, dominantSign)}));
            vec4 v200 = previousSliceAt(sliceCoords + ivec3(${sliceOffset( 1, -1, -1, dominantAxis, dominantSign)}));
            vec4 v010 = previousSliceAt(sliceCoords + ivec3(${sliceOffset(-1,  0, -1, dominantAxis, dominantSign)}));
            vec4 v110 = previousSliceAt(sliceCoords + ivec3(${sliceOffset( 0,  0, -1, dominantAxis, dominantSign)}));
            vec4 v210 = previousSliceAt(sliceCoords + ivec3(${sliceOffset( 1,  0, -1, dominantAxis, dominantSign)}));
            vec4 v020 = previousSliceAt(sliceCoords + ivec3(${sliceOffset(-1,  1, -1, dominantAxis, dominantSign)}));
            vec4 v120 = previousSliceAt(sliceCoords + ivec3(${sliceOffset( 0,  1, -1, dominantAxis, dominantSign)}));
            vec4 v220 = previousSliceAt(sliceCoords + ivec3(${sliceOffset( 1,  1, -1, dominantAxis, dominantSign)}));

            vec4 minValues = vec4(                  
                min4(v000.r, v010.r, v100.r, v110.r),
                min4(v010.g, v020.g, v110.g, v120.g),
                min4(v100.b, v110.b, v200.b, v210.b),
                min4(v110.a, v120.a, v210.a, v220.a) 
            );

            vec4 bounds = max(v111, minValues);
            vec4 shadowedBounds = mix(-bounds, vec4(SHADOWED_ZERO), equal(bounds, vec4(0.0)));
            vec4 vertexShadows = mix(bounds, shadowedBounds, lessThanEqual(v111 - minValues, vec4(tolerance)));

            // A lane on an entry edge has a missing predecessor.
            return mix(vertexShadows, v111, bvec4(
                ${transverseEntry}
            ));
        }

        void main()
        {
            setOutput(computeVertexShadows(outputCoords()));
        }
        `
    }
}

/**
 * Packed Jacobi-style reference pass. Every fragment reads from the previous
 * packed tensor and writes a new packed tensor, so all four lanes advance by
 * one dependency edge per iteration.
 */
class IterateVertexMinmaxValuesProgram implements GPGPUProgram
{
    variableNames = ['A']
    outputShape: [number, number, number, 2, 2]
    userCode: string
    packedInputs = true
    packedOutput = true

    constructor(
        shape: [number, number, number, 2, 2],
        dominantAxis: Axis = 'z',
        dominantSign: Sign = '+',
    ) {
        const [depth, height, width, ] = shape

        this.outputShape = shape
        this.userCode = `
        const float NEG_INF = -3.402823466e+38;

        const ivec3 minCoords = ivec3(0);
        const ivec3 maxCoords = ivec3(${width - 1}, ${height - 1}, ${depth - 1});

        bool validVertexCoords(ivec3 vertexCoords)
        {
            return 
                vertexCoords.x >= minCoords.x && vertexCoords.x <= maxCoords.x &&
                vertexCoords.y >= minCoords.y && vertexCoords.y <= maxCoords.y &&
                vertexCoords.z >= minCoords.z && vertexCoords.z <= maxCoords.z;
        }

        ivec3 outputCoords()
        {
            ivec5 vertexCoords = getOutputCoords();
            return ivec3(vertexCoords.z, vertexCoords.y, vertexCoords.x);
        }

        vec4 vertexMinmaxValuesAt(ivec3 vertexCoords)
        {            
            return validVertexCoords(vertexCoords) ? 
                getA(vertexCoords.z, vertexCoords.y, vertexCoords.x, 0, 0) : vec4(NEG_INF);
        }

        float min4(float a, float b, float c, float d)
        {
            return min(min(min(a, b), c), d);
        }

        vec4 computeVertexMinmaxValues(ivec3 vertexCoords)
        {
            vec4 v111 = vertexMinmaxValuesAt(vertexCoords + ivec3(${vertexOffset( 0,  0,  0, dominantAxis, dominantSign)}));
            vec4 v000 = vertexMinmaxValuesAt(vertexCoords + ivec3(${vertexOffset(-1, -1, -1, dominantAxis, dominantSign)}));
            vec4 v100 = vertexMinmaxValuesAt(vertexCoords + ivec3(${vertexOffset( 0, -1, -1, dominantAxis, dominantSign)}));
            vec4 v200 = vertexMinmaxValuesAt(vertexCoords + ivec3(${vertexOffset( 1, -1, -1, dominantAxis, dominantSign)}));
            vec4 v010 = vertexMinmaxValuesAt(vertexCoords + ivec3(${vertexOffset(-1,  0, -1, dominantAxis, dominantSign)}));
            vec4 v110 = vertexMinmaxValuesAt(vertexCoords + ivec3(${vertexOffset( 0,  0, -1, dominantAxis, dominantSign)}));
            vec4 v210 = vertexMinmaxValuesAt(vertexCoords + ivec3(${vertexOffset( 1,  0, -1, dominantAxis, dominantSign)}));
            vec4 v020 = vertexMinmaxValuesAt(vertexCoords + ivec3(${vertexOffset(-1,  1, -1, dominantAxis, dominantSign)}));
            vec4 v120 = vertexMinmaxValuesAt(vertexCoords + ivec3(${vertexOffset( 0,  1, -1, dominantAxis, dominantSign)}));
            vec4 v220 = vertexMinmaxValuesAt(vertexCoords + ivec3(${vertexOffset( 1,  1, -1, dominantAxis, dominantSign)}));

            vec4 minValues = vec4(                  
                min4(v000.r, v010.r, v100.r, v110.r),
                min4(v010.g, v020.g, v110.g, v120.g),
                min4(v100.b, v110.b, v200.b, v210.b),
                min4(v110.a, v120.a, v210.a, v220.a) 
            );
                        
            return max(v111, minValues);
        }

        void main()
        {
            setOutput(computeVertexMinmaxValues(outputCoords()));
        }
        `
    }
}

/**
 * Promotes signed vertex bounds to packed cell flags.
 *
 * A lane is rejected only when all relevant corners for that ray class are
 * shadowed, keeping the final culling mask conservative.
 */
class ComputeCellShadowsProgram implements GPGPUProgram
{
    variableNames = ['A']
    outputShape: [number, number, number] | [number, number, number, 2, 2]
    userCode: string
    packedInputs = true
    packedOutput = true
    customUniforms = [{ name: 'sliceStart', type: 'int' as const }]

    constructor(
        shape: [number, number, number, 2, 2],
        dominantAxis: Axis = 'z',
        dominantSign: Sign = '+',
        bidirectional: boolean = false,
        compact: boolean = false,
    ) {
        const [depth, height, width, ] = shape

        if (bidirectional) this.variableNames.push('B')

        const cellShape: [number, number, number] = [depth - 1, height - 1, width - 1]
        this.outputShape = compact ? cellShape : [...cellShape, 2, 2]
        this.packedOutput = !compact
        this.userCode = `
        const ivec3 minCoords = ivec3(0);
        const ivec3 maxCoords = ivec3(${width - 1}, ${height - 1}, ${depth - 1});
            
        ivec3 outputCoords()
        {
            ${compact ? 'ivec3' : 'ivec5'} cellCoords = getOutputCoords();
            return ivec3(cellCoords.z, cellCoords.y, cellCoords.x);
        }

        bvec4 vertexShadowsAt(ivec3 vertexCoords)
        {
            vertexCoords = clamp(vertexCoords, minCoords, maxCoords);
            return lessThan(getA(vertexCoords.z, vertexCoords.y, vertexCoords.x, 0, 0), vec4(0.0));
        }

        bvec4 computeCellShadows(ivec3 cellCoords)
        {
            bvec4 v111 = vertexShadowsAt(cellCoords + ivec3(${cellOffset(1, 1, 1, dominantAxis, dominantSign)}));
            bvec4 v110 = vertexShadowsAt(cellCoords + ivec3(${cellOffset(1, 1, 0, dominantAxis, dominantSign)}));
            bvec4 v101 = vertexShadowsAt(cellCoords + ivec3(${cellOffset(1, 0, 1, dominantAxis, dominantSign)}));
            bvec4 v011 = vertexShadowsAt(cellCoords + ivec3(${cellOffset(0, 1, 1, dominantAxis, dominantSign)}));
            bvec4 v100 = vertexShadowsAt(cellCoords + ivec3(${cellOffset(1, 0, 0, dominantAxis, dominantSign)}));
            bvec4 v010 = vertexShadowsAt(cellCoords + ivec3(${cellOffset(0, 1, 0, dominantAxis, dominantSign)}));
            bvec4 v001 = vertexShadowsAt(cellCoords + ivec3(${cellOffset(0, 0, 1, dominantAxis, dominantSign)}));
            bvec4 v000 = vertexShadowsAt(cellCoords + ivec3(${cellOffset(0, 0, 0, dominantAxis, dominantSign)}));

            bvec4 cellShadows = bvec4(
                v111.r && v101.r && v011.r && v001.r && v110.r && v100.r && v010.r,
                v111.g && v101.g && v011.g && v001.g && v110.g && v100.g && v000.g,
                v111.b && v101.b && v011.b && v001.b && v110.b && v000.b && v010.b,
                v111.a && v101.a && v011.a && v001.a && v000.a && v100.a && v010.a 
            );

            return cellShadows;
        }

        void main()
        {
            ivec3 cellCoords = outputCoords();
            ${bidirectional ? `
            ivec3 forwardCellCoords = cellCoords;
            forwardCellCoords.${dominantAxis} += sliceStart;
            vec4 values = getB(forwardCellCoords.z, forwardCellCoords.y, forwardCellCoords.x);
            uint bits = uint(getChannel(values, vec2(forwardCellCoords.y, forwardCellCoords.x)));
            if (bits == 15u)
            {
                setOutput(vec4(1.0));
                return;
            }
            vec4 forwardCellShadows = vec4(notEqual(uvec4(bits) & uvec4(1u, 2u, 4u, 8u), uvec4(0u)));
            setOutput(max(forwardCellShadows, vec4(computeCellShadows(cellCoords))));` : compact ?
            'setOutput(dot(vec4(computeCellShadows(cellCoords)), vec4(1.0, 2.0, 4.0, 8.0)));' :
            'setOutput(vec4(computeCellShadows(cellCoords)));'}
        }
        `
    }
}


/**
 * Prepares one padded source value per vertex.
 */
function computeVertexValues(volume: tf.Tensor3D): tf.Tensor3D
{
    const program = new ComputeVertexValuesProgram(volume.shape)
    return runWebGLProgram(program, [volume], 'float32', [], true) as tf.Tensor3D
}

/**
 * Classifies groups of four vertices during propagation and collects packed
 * cell masks. Chunk boundaries follow the pooling grid so each chunk can be
 * reduced before the outputs are assembled.
 */
function computeSweptCellShadows(
    vertexValues: tf.Tensor3D,
    axis: Axis,
    sign: Sign,
    tolerance: number,
    blockSize: number,
    forwardCellShadows?: tf.Tensor3D,
    compact: boolean = false,
): tf.Tensor[]
{
    return tf.tidy(() => {
        const dimension = su.axisToDimension(axis)
        const backwards = sign === '-'
        const shape: [number, number, number, 2, 2] = [...vertexValues.shape, 2, 2]
        const count = shape[dimension]
        shape[dimension] = 1

        const first = backwards ? count - 1 : 0
        const end = backwards ? -1 : count
        const step = backwards ? -1 : 1
        const propagate = new PropagateVertexShadowsProgram(shape, vertexValues.shape, axis, sign, first, Boolean(forwardCellShadows))
        const cellsPerChunk = Math.max(1, Math.floor(15 / blockSize)) * blockSize
        const blocks: tf.Tensor[] = []
        const previous = tf.zeros(shape)
        const inputs = forwardCellShadows ? [vertexValues, previous, forwardCellShadows] : [vertexValues, previous]

        let slices = [runWebGLProgram(propagate, inputs, 'float32', [[first], [tolerance]], true)]
        previous.dispose()
        let sliceStart = first
        // Start a reverse sweep with the partial chunk at the high end.
        let cellCount = backwards ? first % cellsPerChunk || cellsPerChunk : cellsPerChunk

        for (let i = first + step; i !== end; i += step)
        {
            inputs[1] = slices[slices.length - 1]
            const current = runWebGLProgram(propagate, inputs, 'float32', [[i], [tolerance]], true)
            slices.push(current)
            const finished = i + step === end
            if (slices.length - 1 < cellCount && !finished) continue

            // Both chunks use this boundary plane. The stack consumes its inputs.
            if (!finished) slices[slices.length - 1] = current.clone()
            const vertexShadows = stack3dPacked(backwards ? slices.reverse() : slices, dimension) as tf.Tensor5D
            const cellShadows = computeCellShadows(vertexShadows, axis, sign, Math.min(sliceStart, i), forwardCellShadows, compact)
            vertexShadows.dispose()

            if (blockSize === 1 || compact)
                blocks.push(cellShadows)
            else
            {
                blocks.push(minPool3dPacked(cellShadows as tf.Tensor5D, blockSize, blockSize, 0, 'ceil'))
                cellShadows.dispose()
            }

            slices = [current]
            sliceStart = i
            cellCount = cellsPerChunk
        }

        return backwards ? blocks.reverse() : blocks
    })
}

/**
 * Slow packed reference implementation of directional minmax propagation.
 */
function iterateVertexMinmaxValues(
    vertexValues: tf.Tensor5D,
    axis: su.Axis,
    sign: Sign,
    iterations: number,
    verbose: boolean = false
): tf.Tensor5D
{    
    const shape = vertexValues.shape as [number, number, number, 2, 2]
    const propagate = new IterateVertexMinmaxValuesProgram(shape, axis, sign)

    let prev = vertexValues.clone() 

    for (let i = 0; i < iterations; i += 1)
    {
        const next = runWebGLProgram(propagate, [prev], 'float32', [], true)
        tf.dispose(prev)
        prev = next as tf.Tensor5D
    }

    const vertexMinmaxValues = prev
    if (verbose) logMean3d('vertexMinmaxValues', vertexMinmaxValues)

    return vertexMinmaxValues as tf.Tensor5D
}

/**
 * Converts signed vertex bounds into packed cell flags.
 */
function computeCellShadows(
    vertexShadows: tf.Tensor5D,
    axis: Axis,
    sign: Sign,
    sliceStart: number,
    forwardCellShadows?: tf.Tensor3D,
    compact: boolean = false,
): tf.Tensor
{
    const shape = vertexShadows.shape as [number, number, number, 2, 2]
    const program = new ComputeCellShadowsProgram(shape, axis, sign, Boolean(forwardCellShadows), compact)
    const inputs = forwardCellShadows ? [vertexShadows, forwardCellShadows] : [vertexShadows]
    return runWebGLProgram(program, inputs, compact ? 'float32' : 'bool', [[sliceStart]], true)
}

/**
 * Computes four unidirectional conservative cell-rejection masks in packed lanes.
 */
export function computeUnidirectionalShadowMaps(
    volume: tf.Tensor3D,
    dominantAxis: Axis,
    dominantSign: Sign,
    errorTolerance: number,
    blockSize: number,
    verbose: boolean = false
): tf.Tensor5D
{
    return tf.tidy(() => {
        const vertexValues = computeVertexValues(volume)
        const blocks = computeSweptCellShadows(vertexValues, dominantAxis, dominantSign, errorTolerance, blockSize)
        vertexValues.dispose()
        const shadowMaps = stack3dPackedBlocks(blocks, su.axisToDimension(dominantAxis)) as tf.Tensor5D
        if (verbose) logMean3d('shadowMaps', shadowMaps)

        return shadowMaps
    })
}

/**
 * Computes packed conservative masks for both directions of the same ray family.
 */
export function computeBidirectionalShadowMaps(
    volume: tf.Tensor3D,
    dominantAxis: Axis,
    dominantSign: Sign,
    errorTolerance: number,
    blockSize: number,
    verbose: boolean = false
): tf.Tensor5D
{
    return tf.tidy(() => {
        const vertexValues = computeVertexValues(volume)
        const dimension = su.axisToDimension(dominantAxis)
        // Four forward flags fit exactly in one half-float value per cell.
        const forwardBlocks = computeSweptCellShadows(vertexValues, dominantAxis, dominantSign, errorTolerance, 1, undefined, true)
        const forwardFlags = stack3dBlocks(forwardBlocks, dimension)
        const backend = tf.backend() as MathBackendWebGL
        const packedFlags = backend.packTensor(forwardFlags)
        const forwardCellShadows = tf.engine().makeTensorFromTensorInfo(packedFlags) as tf.Tensor3D
        forwardFlags.dispose()
        if (verbose) logMean3d('forwardCellShadows', forwardCellShadows)

        const backwardSign = su.reverseSign(dominantSign)
        const bidirectionalBlocks = computeSweptCellShadows(
            vertexValues, dominantAxis, backwardSign, errorTolerance, blockSize, forwardCellShadows,
        )
        tf.dispose([vertexValues, forwardCellShadows])
        const shadowMaps = stack3dPackedBlocks(bidirectionalBlocks, dimension) as tf.Tensor5D
        if (verbose) logMean3d('shadowMaps', shadowMaps)

        return shadowMaps
    })
}

/**
 * Computes packed conservative masks, then measures unidirectional distances
 * while preserving the RGBA octant lane layout.
 */
export function computeUnidirectionalDistanceMaps(
    volume: tf.Tensor3D,
    dominantAxis: Axis,
    dominantSign: Sign,
    errorTolerance: number,
    blockSize: number,
    maxDistance: number,
    verbose: boolean = false
): tf.Tensor5D
{
    const shadowMaps = computeBidirectionalShadowMaps(volume, dominantAxis, dominantSign, errorTolerance, blockSize, verbose)
    const distanceMaps = DistanceUtils.computeUnidirectionalDistanceMaps(shadowMaps, dominantAxis, dominantSign, maxDistance, verbose)
    tf.dispose(shadowMaps)

    return distanceMaps
}

/**
 * Computes packed conservative masks for both dominant-axis directions, then
 * measures bidirectional distances in the same packed lane layout.
 */
export function computeBidirectionalDistanceMaps(
    volume: tf.Tensor3D,
    dominantAxis: Axis,
    dominantSign: Sign,
    errorTolerance: number,
    blockSize: number,
    maxDistance: number,
    verbose: boolean = false
): tf.Tensor5D
{
    const shadowMaps = computeBidirectionalShadowMaps(volume, dominantAxis, dominantSign, errorTolerance, blockSize, verbose)
    const distanceMaps = DistanceUtils.computeBidirectionalDistanceMaps(shadowMaps, dominantAxis, dominantSign, maxDistance, verbose)
    tf.dispose(shadowMaps)

    return distanceMaps
}


/**
 * Convenience wrapper that extracts one octant from the packed unidirectional
 * shadow maps.
 */
export function computeUnidirectionalShadowMap(
    volume: tf.Tensor3D,
    dominantAxis: Axis,
    directionOctant: Octant,
    errorTolerance: number,
    blockSize: number,
    verbose: boolean = false
): tf.Tensor3D
{
    const dominantSign = su.getOctantSign(directionOctant, dominantAxis)
    const shadowMaps = computeUnidirectionalShadowMaps(volume, dominantAxis, dominantSign, errorTolerance, blockSize, verbose)
    const shadowMap = extractTensorFromAxisOctant(shadowMaps, dominantAxis, directionOctant)
    tf.dispose(shadowMaps)

    return shadowMap as tf.Tensor3D
}

/**
 * Convenience wrapper that extracts one octant from the packed bidirectional
 * shadow maps.
 */
export function computeBidirectionalShadowMap(
    volume: tf.Tensor3D,
    dominantAxis: Axis,
    directionOctant: Octant,
    errorTolerance: number,
    blockSize: number,
    verbose: boolean = false
): tf.Tensor3D
{
    const dominantSign = su.getOctantSign(directionOctant, dominantAxis)
    const shadowMaps = computeBidirectionalShadowMaps(volume, dominantAxis, dominantSign, errorTolerance, blockSize, verbose)
    const shadowMap = extractTensorFromAxisOctant(shadowMaps, dominantAxis, directionOctant)
    tf.dispose(shadowMaps)

    return shadowMap as tf.Tensor3D
}

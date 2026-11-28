
import * as tf from '@tensorflow/tfjs'
import * as su from '../../Utils/ShadowMapUtils'
import { GPGPUProgram } from '@tensorflow/tfjs-backend-webgl'
import { MathBackendWebGL } from '@tensorflow/tfjs-backend-webgl'
import { unstack3dPacked } from './unstack3dPacked'
import { stack3dPacked } from './stack3dPacked'
import { minPool3d } from './pool3d'
import { type Octant, type Axis } from '../../Utils/ShadowMapUtils'

/**
 * Face-based directional shadow-map preprocessing for MIP distance maps.
 *
 * Each cell stores three face lanes: x, y, and z. The min pass stores the
 * minimum source value touching each outgoing face; the propagation pass turns
 * those local minima into directional bottleneck values along one ray family.
 * The default sweep uses the fused three-slice refinement. The exports ending
 * in 2 keep the original iterative reference implementation.
 *
 * Integration: place this file beside GPGPUShadowMapFaces.ts and import the
 * same computeUnidirectionalShadowMap / computeBidirectionalShadowMap names
 * from this module instead. The existing utility imports, arguments, packed
 * layout, tolerance, pooling and forward/backward classifiers are unchanged.
 *
 * History model: canonical directions (a,b,1), 0 <= a,b <= 1, with the same
 * strict crossing-word table used by the three-slice reference. Boundary cells
 * and incomplete windows use the one-slice recurrence. This refinement does
 * not introduce a new face/cell removal criterion.
 *
 * Shader stencils are written in a canonical local space where rays advance
 * through local +z. Offset helpers remap that stencil to the requested dominant
 * axis and octant, while TensorFlow storage stays in [z, y, x] order.
 */

function xyz(zyx: [number, number, number]): string
{
    return [zyx[2], zyx[1], zyx[0]].join(', ')
}

/**
 * Offset for cell-corner addressing in the initial face min/max pass.
 * Reversal mirrors a unit cell corner: coordinate 0 becomes 1 and coordinate
 * 1 becomes 0.
 */
function voxelOffset(
    x: number,
    y: number,
    z: number,
    dominantAxis: Axis,
    directionOctant: Octant
): string
{
    const { permute, reverse } = su.dominantAxisOctantToPermuteReverse(dominantAxis, directionOctant)

    const zyx = su.applyPermutation([z, y, x], permute)

    for (const dimension of reverse) zyx[dimension] = 1 - zyx[dimension]

    return xyz(zyx)
}

/**
 * Offset for propagated face-map addressing. Reversal flips the signed offset.
 */
function cellOffset(
    x: number,
    y: number,
    z: number,
    dominantAxis: Axis,
    directionOctant: Octant
): string
{
    const { permute, reverse } = su.dominantAxisOctantToPermuteReverse(dominantAxis, directionOctant)

    const zyx = su.applyPermutation([z, y, x], permute)

    for (const dimension of reverse) zyx[dimension] = -zyx[dimension]

    return xyz(zyx)
}

/**
 * Offset for slice propagation. The previous sweep-plane is supplied as a
 * separate tensor, so movement along the sweep axis is erased.
 */
function sliceOffset(
    x: number,
    y: number,
    z: number,
    dominantAxis: Axis,
    directionOctant: Octant
): string
{
    const { permute, reverse } = su.dominantAxisOctantToPermuteReverse(dominantAxis, directionOctant)

    const zyx = su.applyPermutation([z, y, x], permute)

    for (const dimension of reverse) zyx[dimension] = -zyx[dimension]

    zyx[permute[0]] = 0

    return xyz(zyx)
}

/**
 * Logs the mean over spatial axes without downloading the full tensor.
 */
function logMean3d(name: string, tensor: tf.Tensor): void
{
    console.log(name, tf.tidy(() => tensor.mean([0, 1, 2]).dataSync()))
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

/**
 * Removes backward-pass occluders that were already rejected by the forward
 * pass. A holed face contributes NEG_INF, so it cannot raise later bottlenecks.
 */
class HollowFaceMinValuesProgram implements GPGPUProgram
{
    variableNames = ['A', 'B']
    outputShape: [number, number, number, 2, 2]
    userCode: string
    packedInputs = true
    packedOutput = true

    constructor(
        shape: [number, number, number, 2, 2],
        dominantAxis: Axis = 'z',
        directionOctant: Octant = '+++',
    ) 
    {
        const [depth, height, width, ] = shape

        this.outputShape = shape
        this.userCode = `
        const float NEG_INF = -3.402823466e+38;

        const ivec3 minCoords = ivec3(0);
        const ivec3 maxCoords = ivec3(${width - 1}, ${height - 1}, ${depth - 1});

        bool validCellCoords(ivec3 cellCoords)
        {
            return 
                cellCoords.x >= minCoords.x && cellCoords.x <= maxCoords.x &&
                cellCoords.y >= minCoords.y && cellCoords.y <= maxCoords.y &&
                cellCoords.z >= minCoords.z && cellCoords.z <= maxCoords.z;
        }

        ivec3 outputCoords()
        {
            ivec5 cellCoords = getOutputCoords();
            return ivec3(cellCoords.z, cellCoords.y, cellCoords.x);
        }

        vec3 faceMinValueAt(ivec3 cellCoords)
        {
            return getA(cellCoords.z, cellCoords.y, cellCoords.x, 0, 0).xyz;
        }

        bvec3 faceHolesAt(ivec3 cellCoords)
        {
            return greaterThan(getB(cellCoords.z, cellCoords.y, cellCoords.x, 0, 0).xyz, vec3(0.5));
        }

        void main()
        {
            ivec3 cellCoords = outputCoords();

            vec3 faceMinValues = faceMinValueAt(cellCoords);
            bvec3 faceHoles = faceHolesAt(cellCoords);
            
            faceMinValues.x = faceHoles.x ? NEG_INF : faceMinValues.x;
            faceMinValues.y = faceHoles.y ? NEG_INF : faceMinValues.y;
            faceMinValues.z = faceHoles.z ? NEG_INF : faceMinValues.z;

            setOutput(vec4(faceMinValues, 0.0));
        }
        `
    }
}

/**
 * Initializes the face map from voxel data. Each output cell samples the eight
 * neighboring voxel corners and stores one minimum per outgoing face.
 */
class ComputeFaceMinValuesProgram implements GPGPUProgram
{
    variableNames = ['A']
    outputShape: [number, number, number, 2, 2]
    userCode: string
    packedInputs = false
    packedOutput = true

    constructor(
        shape: [number, number, number],
        dominantAxis: Axis = 'z',
        directionOctant: Octant = '+++',
    ) {
        const [depth, height, width] = shape

        this.outputShape = [depth + 1, height + 1, width + 1, 2, 2]
        this.userCode = `
        const float NEG_INF = -3.402823466e+38;

        const ivec3 minCoords = ivec3(0);
        const ivec3 maxCoords = ivec3(${width - 1}, ${height - 1}, ${depth - 1});

        bool validVoxelCoords(ivec3 voxelCoords)
        {
            return 
                voxelCoords.x >= minCoords.x && voxelCoords.x <= maxCoords.x &&
                voxelCoords.y >= minCoords.y && voxelCoords.y <= maxCoords.y &&
                voxelCoords.z >= minCoords.z && voxelCoords.z <= maxCoords.z;
        }

        ivec3 outputCoords()
        {
            ivec5 cellCoords = getOutputCoords();
            return ivec3(cellCoords.z, cellCoords.y, cellCoords.x);
        }

        float voxelValueAt(ivec3 voxelCoords)
        {
            voxelCoords = clamp(voxelCoords, minCoords, maxCoords);
            return getA(voxelCoords.z, voxelCoords.y, voxelCoords.x);
        }

        struct CellValues
        {
            float v000;
            float v100;
            float v010;
            float v001;
            float v011;
            float v101;
            float v110;
            float v111;
        };

        CellValues sampleCellValues(ivec3 cellCoords)
        {
            ivec3 voxelCoords = cellCoords - 1;

            CellValues c;

            c.v000 = voxelValueAt(voxelCoords + ivec3(${voxelOffset(0, 0, 0, dominantAxis, directionOctant)}));
            c.v100 = voxelValueAt(voxelCoords + ivec3(${voxelOffset(1, 0, 0, dominantAxis, directionOctant)}));
            c.v010 = voxelValueAt(voxelCoords + ivec3(${voxelOffset(0, 1, 0, dominantAxis, directionOctant)}));
            c.v001 = voxelValueAt(voxelCoords + ivec3(${voxelOffset(0, 0, 1, dominantAxis, directionOctant)}));
            c.v011 = voxelValueAt(voxelCoords + ivec3(${voxelOffset(0, 1, 1, dominantAxis, directionOctant)}));
            c.v101 = voxelValueAt(voxelCoords + ivec3(${voxelOffset(1, 0, 1, dominantAxis, directionOctant)}));
            c.v110 = voxelValueAt(voxelCoords + ivec3(${voxelOffset(1, 1, 0, dominantAxis, directionOctant)}));
            c.v111 = voxelValueAt(voxelCoords + ivec3(${voxelOffset(1, 1, 1, dominantAxis, directionOctant)}));

            return c;
        }

        float min4(float a, float b, float c, float d)
        {
            return min(min(min(a, b), c), d);
        }

        float computeXFaceMinValue(CellValues c)
        {
            return min4(c.v100, c.v110, c.v101, c.v111);
        }

        float computeYFaceMinValue(CellValues c)
        {
            return min4(c.v010, c.v110, c.v011, c.v111);
        }

        float computeZFaceMinValue(CellValues c)
        {
            return min4(c.v001, c.v011, c.v101, c.v111);
        }

        vec3 computeFaceMinValues(ivec3 cellCoords)
        {
            CellValues c = sampleCellValues(cellCoords);

            return vec3(computeXFaceMinValue(c), computeYFaceMinValue(c), computeZFaceMinValue(c));
        }

        void main()
        {
            setOutput(vec4(computeFaceMinValues(outputCoords()), 0.0));
        }
        `
    }
}

/**
 * Same cell-corner sampling as the min pass, but stores maxima for the final
 * tolerance comparison against the propagated bottleneck values.
 */
class ComputeFaceMaxValuesProgram implements GPGPUProgram
{
    variableNames = ['A']
    outputShape: [number, number, number, 2, 2]
    userCode: string
    packedInputs = false
    packedOutput = true

    constructor(
        shape: [number, number, number],
        dominantAxis: Axis = 'z',
        directionOctant: Octant = '+++'
    ) {
        const [depth, height, width] = shape

        this.outputShape = [depth + 1, height + 1, width + 1, 2, 2]
        this.userCode = `
        const float NEG_INF = -3.402823466e+38;

        const ivec3 minCoords = ivec3(0);
        const ivec3 maxCoords = ivec3(${width - 1}, ${height - 1}, ${depth - 1});

        bool validVoxelCoords(ivec3 voxelCoords)
        {
            return 
                voxelCoords.x >= minCoords.x && voxelCoords.x <= maxCoords.x &&
                voxelCoords.y >= minCoords.y && voxelCoords.y <= maxCoords.y &&
                voxelCoords.z >= minCoords.z && voxelCoords.z <= maxCoords.z;
        }

        ivec3 outputCoords()
        {
            ivec5 cellCoords = getOutputCoords();
            return ivec3(cellCoords.z, cellCoords.y, cellCoords.x);
        }

        float voxelValueAt(ivec3 voxelCoords)
        {
            voxelCoords = clamp(voxelCoords, minCoords, maxCoords);
            return getA(voxelCoords.z, voxelCoords.y, voxelCoords.x);
        }

        struct CellValues
        {
            float v000;
            float v100;
            float v010;
            float v001;
            float v011;
            float v101;
            float v110;
            float v111;
        };

        CellValues sampleCellValues(ivec3 cellCoords)
        {
            ivec3 voxelCoords = cellCoords - 1;

            CellValues c;

            c.v000 = voxelValueAt(voxelCoords + ivec3(${voxelOffset(0, 0, 0, dominantAxis, directionOctant)}));
            c.v100 = voxelValueAt(voxelCoords + ivec3(${voxelOffset(1, 0, 0, dominantAxis, directionOctant)}));
            c.v010 = voxelValueAt(voxelCoords + ivec3(${voxelOffset(0, 1, 0, dominantAxis, directionOctant)}));
            c.v001 = voxelValueAt(voxelCoords + ivec3(${voxelOffset(0, 0, 1, dominantAxis, directionOctant)}));
            c.v011 = voxelValueAt(voxelCoords + ivec3(${voxelOffset(0, 1, 1, dominantAxis, directionOctant)}));
            c.v101 = voxelValueAt(voxelCoords + ivec3(${voxelOffset(1, 0, 1, dominantAxis, directionOctant)}));
            c.v110 = voxelValueAt(voxelCoords + ivec3(${voxelOffset(1, 1, 0, dominantAxis, directionOctant)}));
            c.v111 = voxelValueAt(voxelCoords + ivec3(${voxelOffset(1, 1, 1, dominantAxis, directionOctant)}));

            return c;
        }

        float max4(float a, float b, float c, float d)
        {
            return max(max(max(a, b), c), d);
        }

        float computeXFaceMaxValue(CellValues c)
        {
            return max4(c.v100, c.v110, c.v101, c.v111);
        }

        float computeYFaceMaxValue(CellValues c)
        {
            return max4(c.v010, c.v110, c.v011, c.v111);
        }

        float computeZFaceMaxValue(CellValues c)
        {
            return max4(c.v001, c.v011, c.v101, c.v111);
        }

        vec3 computeFaceMaxValues(ivec3 cellCoords)
        {
            CellValues c = sampleCellValues(cellCoords);

            return vec3(computeXFaceMaxValue(c), computeYFaceMaxValue(c), computeZFaceMaxValue(c));
        }

        void main()
        {
            setOutput(vec4(computeFaceMaxValues(outputCoords()), 0.0));
        }
        `
    }
}

/**
 * Ordered slice-sweep propagation. A is the current raw slice; B is the already
 * propagated previous slice, so this behaves like a Gauss-Seidel-style dynamic
 * program along the dominant axis.
 */
class PropagateFaceMinmaxValuesProgram implements GPGPUProgram
{
    variableNames = ['A', 'B']
    outputShape: [number, number, number, 2, 2]
    userCode: string
    packedInputs = true
    packedOutput = true
    customUniforms = [{ name: 'slice', type: 'int' as const }]

    constructor(
        shape: [number, number, number, 2, 2],
        dominantAxis: Axis = 'z',
        directionOctant: Octant = '+++'
    ) {
        const [depth, height, width] = shape

        this.outputShape = shape
        this.userCode = `
        const float NEG_INF = -3.402823466e+38;

        const ivec3 minCoords = ivec3(0);
        const ivec3 maxCoords = ivec3(${width - 1}, ${height - 1}, ${depth - 1});

        bool validSliceCoords(ivec3 sliceCoords)
        {
            return 
                sliceCoords.x >= minCoords.x && sliceCoords.x <= maxCoords.x &&
                sliceCoords.y >= minCoords.y && sliceCoords.y <= maxCoords.y &&
                sliceCoords.z >= minCoords.z && sliceCoords.z <= maxCoords.z;
        }

        ivec3 outputCoords()
        {
            ivec5 sliceCoords = getOutputCoords();
            return ivec3(sliceCoords.z, sliceCoords.y, sliceCoords.x);
        }

        vec3 currentSliceAt(ivec3 sliceCoords)
        {
            return validSliceCoords(sliceCoords) ? 
                getA(sliceCoords.z, sliceCoords.y, sliceCoords.x, 0, 0).xyz : vec3(NEG_INF);
        }

        vec3 previousSliceAt(ivec3 sliceCoords)
        {
            return validSliceCoords(sliceCoords) ? 
                getB(sliceCoords.z, sliceCoords.y, sliceCoords.x, 0, 0).xyz : vec3(NEG_INF);
        }

        float computeXFaceMinmaxValue(vec3 c111, vec3 c110, vec3 c101, vec3 c100)
        {
            float minValues = min(c110.z, max(c101.y, c100.z));
            return max(c111.x, minValues);
        }

        float computeYFaceMinmaxValue(vec3 c111, vec3 c110, vec3 c011, vec3 c010)
        {
            float minValues = min(c110.z, max(c011.x, c010.z));
            return max(c111.y, minValues);
        }

        float computeZFaceMinmaxValue(vec3 c111, vec3 c110, vec3 c101, vec3 c011)
        {
            float minValues = min(c110.z, min(c101.y, c011.x));
            return max(c111.z, minValues);
        }

        vec3 computeFaceMinmaxValues(ivec3 sliceCoords)
        {
            vec3 c111 =  currentSliceAt(sliceCoords + ivec3(${sliceOffset( 0,  0,  0, dominantAxis, directionOctant)}));
            vec3 c011 =  currentSliceAt(sliceCoords + ivec3(${sliceOffset(-1,  0,  0, dominantAxis, directionOctant)}));
            vec3 c101 =  currentSliceAt(sliceCoords + ivec3(${sliceOffset( 0, -1,  0, dominantAxis, directionOctant)}));
            vec3 c001 =  currentSliceAt(sliceCoords + ivec3(${sliceOffset(-1, -1,  0, dominantAxis, directionOctant)}));
            vec3 c110 = previousSliceAt(sliceCoords + ivec3(${sliceOffset( 0,  0, -1, dominantAxis, directionOctant)}));
            vec3 c010 = previousSliceAt(sliceCoords + ivec3(${sliceOffset(-1,  0, -1, dominantAxis, directionOctant)}));
            vec3 c100 = previousSliceAt(sliceCoords + ivec3(${sliceOffset( 0, -1, -1, dominantAxis, directionOctant)}));
            vec3 c000 = previousSliceAt(sliceCoords + ivec3(${sliceOffset(-1, -1, -1, dominantAxis, directionOctant)}));

            c111.x = computeXFaceMinmaxValue(c111, c110, c101, c100);
            c111.y = computeYFaceMinmaxValue(c111, c110, c011, c010);

            c011.x = computeXFaceMinmaxValue(c011, c010, c001, c000);
            c101.y = computeYFaceMinmaxValue(c101, c100, c001, c000);
            c111.z = computeZFaceMinmaxValue(c111, c110, c101, c011);

            return c111;
        }

        void main()
        {
            setOutput(vec4(computeFaceMinmaxValues(outputCoords()), 0.0));
        }
        `
    }
}

/**
 * Three-slice refinement, fused with the one-slice baseline.
 *
 * A, B, C: raw face minima at k, k-1, k-2.
 * D: propagated face values at k-3.
 * E: propagated face values at k-1, used by the baseline.
 *
 * The first history slice retains the last lateral crossing. The second
 * retains compatibility with the next lateral crossing. These three-lane
 * states factor the 209 admissible histories without enumerating paths.
 * They are local temporaries, not additional persistent tensor channels.
 */
class PropagateFaceMinmaxValuesThreeSlicesProgram implements GPGPUProgram
{
    variableNames = ['A', 'B', 'C', 'D', 'E']
    outputShape: [number, number, number, 2, 2]
    userCode: string
    packedInputs = true
    packedOutput = true

    constructor(
        shape: [number, number, number, 2, 2],
        dominantAxis: Axis = 'z',
        directionOctant: Octant = '+++'
    ) {
        const [depth, height, width] = shape

        this.outputShape = shape

        // cxyz uses integer stencil coordinates: current cell = c333.
        // Layers 3, 2, 1 are raw; layer 0 is the older propagated source.
        // These loops only emit fixed stencil loads/calls at construction time.
        const samples: string[] = []
        const firstSlice: string[] = []
        const secondSlice: string[] = []

        for (let z = 0; z <= 2; z += 1)
        {
            const input = z === 0 ? 'D' : z === 1 ? 'C' : 'B'
            const start = z === 2 ? 1 : 0

            for (let y = start; y <= 3; y += 1)
            for (let x = start; x <= 3; x += 1)
            {
                const name = `c${x}${y}${z}`
                const offset = sliceOffset(x - 3, y - 3, 0, dominantAxis, directionOctant)

                samples.push(`ivec3 p${name} = sliceCoords + ivec3(${offset});`)
                samples.push(`vec3 ${name} = get${input}(p${name}.z, p${name}.y, p${name}.x, 0, 0).xyz;`)
            }
        }

        for (let y = 1; y <= 3; y += 1)
        for (let x = 1; x <= 3; x += 1)
        {
            firstSlice.push(`vec3 h${x}${y}1 = computeFirstSliceMinmaxValues(
                c${x}${y}1, c${x-1}${y}1, c${x}${y-1}1, c${x-1}${y-1}1,
                c${x}${y}0, c${x-1}${y}0, c${x}${y-1}0, c${x-1}${y-1}0);`)
        }

        for (let y = 2; y <= 3; y += 1)
        for (let x = 2; x <= 3; x += 1)
        {
            secondSlice.push(`vec3 h${x}${y}2 = computeSecondSliceMinmaxValues(
                c${x}${y}2, c${x-1}${y}2, c${x}${y-1}2, c${x-1}${y-1}2,
                h${x}${y}1, h${x-1}${y}1, h${x}${y-1}1, h${x-1}${y-1}1);`)
        }

        this.userCode = `
        const float NEG_INF = -3.402823466e+38;

        const ivec3 minCoords = ivec3(0);
        const ivec3 maxCoords = ivec3(${width - 1}, ${height - 1}, ${depth - 1});

        bool validSliceCoords(ivec3 sliceCoords)
        {
            return
                sliceCoords.x >= minCoords.x && sliceCoords.x <= maxCoords.x &&
                sliceCoords.y >= minCoords.y && sliceCoords.y <= maxCoords.y &&
                sliceCoords.z >= minCoords.z && sliceCoords.z <= maxCoords.z;
        }

        ivec3 outputCoords()
        {
            ivec5 sliceCoords = getOutputCoords();
            return ivec3(sliceCoords.z, sliceCoords.y, sliceCoords.x);
        }

        vec3 currentSliceAt(ivec3 sliceCoords)
        {
            return validSliceCoords(sliceCoords) ?
                getA(sliceCoords.z, sliceCoords.y, sliceCoords.x, 0, 0).xyz : vec3(NEG_INF);
        }

        vec3 previousSliceAt(ivec3 sliceCoords)
        {
            return validSliceCoords(sliceCoords) ?
                getE(sliceCoords.z, sliceCoords.y, sliceCoords.x, 0, 0).xyz : vec3(NEG_INF);
        }

        // The same local one-slice update as PropagateFaceMinmaxValuesProgram.
        float computeXFaceMinmaxValue(vec3 c111, vec3 c110, vec3 c101, vec3 c100)
        {
            float minValues = min(c110.z, max(c101.y, c100.z));
            return max(c111.x, minValues);
        }

        float computeYFaceMinmaxValue(vec3 c111, vec3 c110, vec3 c011, vec3 c010)
        {
            float minValues = min(c110.z, max(c011.x, c010.z));
            return max(c111.y, minValues);
        }

        float computeZFaceMinmaxValue(vec3 c111, vec3 c110, vec3 c101, vec3 c011)
        {
            float minValues = min(c110.z, min(c101.y, c011.x));
            return max(c111.z, minValues);
        }

        vec3 computeBaselineMinmaxValues(
            vec3 c111, vec3 c011, vec3 c101, vec3 c001,
            vec3 c110, vec3 c010, vec3 c100, vec3 c000)
        {
            c111.x = computeXFaceMinmaxValue(c111, c110, c101, c100);
            c111.y = computeYFaceMinmaxValue(c111, c110, c011, c010);

            c011.x = computeXFaceMinmaxValue(c011, c010, c001, c000);
            c101.y = computeYFaceMinmaxValue(c101, c100, c001, c000);
            c111.z = computeZFaceMinmaxValue(c111, c110, c101, c011);

            return c111;
        }

        // Oldest slice, ending on Z. Lane meanings:
        // x: direct, X, YX    (exclude histories whose last lateral face is Y)
        // y: direct, Y, XY    (exclude histories whose last lateral face is X)
        // z: direct, X, Y, XY, YX
        vec3 computeFirstSliceMinmaxValues(
            vec3 c111, vec3 c011, vec3 c101, vec3 c001,
            vec3 c110, vec3 c010, vec3 c100, vec3 c000)
        {
            float xMinmaxValue = computeXFaceMinmaxValue(c011, c010, c001, c000);
            float yMinmaxValue = computeYFaceMinmaxValue(c101, c100, c001, c000);

            float xMinValues = min(c110.z, xMinmaxValue);
            float yMinValues = min(c110.z, yMinmaxValue);
            float zMinValues = min(xMinValues, yMinValues);

            return max(vec3(c111.z), vec3(xMinValues, yMinValues, zMinValues));
        }

        // Middle slice, ending on Z. Lane meanings:
        // x: older two-slice histories compatible with a next word X or XY
        // y: older two-slice histories compatible with a next word Y or YX
        // z: all older two-slice histories (no next lateral crossing)
        //
        // For next X/XY, a middle YX cannot follow an oldest Y/XY.
        // For next Y/YX, a middle XY cannot follow an oldest X/YX.
        // These two restrictions remove exactly the 16 infeasible histories.
        vec3 computeSecondSliceMinmaxValues(
            vec3 c111, vec3 c011, vec3 c101, vec3 c001,
            vec3 h110, vec3 h010, vec3 h100, vec3 h000)
        {
            float directMinValues = min(h110.z,
                min(max(c011.x, h010.z), max(c101.y, h100.z)));

            float xyMinValue = max(c101.y, c001.x);
            float yxMinValue = max(c011.x, c001.y);
            float xyMinmaxValue = max(xyMinValue, h000.z);
            float yxMinmaxValue = max(yxMinValue, h000.z);

            float xMinValues = min(directMinValues, min(xyMinmaxValue, max(yxMinValue, h000.x)));
            float yMinValues = min(directMinValues, min(max(xyMinValue, h000.y), yxMinmaxValue));
            float zMinValues = min(directMinValues, min(xyMinmaxValue, yxMinmaxValue));

            return max(vec3(c111.z), vec3(xMinValues, yMinValues, zMinValues));
        }

        float computeXFaceHistoryMinmaxValue(vec3 c111, vec3 h110, vec3 c101, vec3 h100)
        {
            float minValues = min(h110.x, max(c101.y, h100.y));
            return max(c111.x, minValues);
        }

        float computeYFaceHistoryMinmaxValue(vec3 c111, vec3 h110, vec3 c011, vec3 h010)
        {
            float minValues = min(h110.y, max(c011.x, h010.x));
            return max(c111.y, minValues);
        }

        // Current slice: return actual X/Y/Z face bounds, not history states.
        vec3 computeThirdSliceMinmaxValues(
            vec3 c111, vec3 c011, vec3 c101, vec3 c001,
            vec3 h110, vec3 h010, vec3 h100, vec3 h000)
        {
            c111.x = computeXFaceHistoryMinmaxValue(c111, h110, c101, h100);
            c111.y = computeYFaceHistoryMinmaxValue(c111, h110, c011, h010);

            c011.x = computeXFaceHistoryMinmaxValue(c011, h010, c001, h000);
            c101.y = computeYFaceHistoryMinmaxValue(c101, h100, c001, h000);
            c111.z = computeZFaceMinmaxValue(c111, h110, c101, c011);

            return c111;
        }

        vec3 computeFaceMinmaxValues(ivec3 sliceCoords)
        {
            vec3 c333 =  currentSliceAt(sliceCoords + ivec3(${sliceOffset( 0,  0, 0, dominantAxis, directionOctant)}));
            vec3 c233 =  currentSliceAt(sliceCoords + ivec3(${sliceOffset(-1,  0, 0, dominantAxis, directionOctant)}));
            vec3 c323 =  currentSliceAt(sliceCoords + ivec3(${sliceOffset( 0, -1, 0, dominantAxis, directionOctant)}));
            vec3 c223 =  currentSliceAt(sliceCoords + ivec3(${sliceOffset(-1, -1, 0, dominantAxis, directionOctant)}));
            vec3 p333 = previousSliceAt(sliceCoords + ivec3(${sliceOffset( 0,  0, 0, dominantAxis, directionOctant)}));
            vec3 p233 = previousSliceAt(sliceCoords + ivec3(${sliceOffset(-1,  0, 0, dominantAxis, directionOctant)}));
            vec3 p323 = previousSliceAt(sliceCoords + ivec3(${sliceOffset( 0, -1, 0, dominantAxis, directionOctant)}));
            vec3 p223 = previousSliceAt(sliceCoords + ivec3(${sliceOffset(-1, -1, 0, dominantAxis, directionOctant)}));

            vec3 baselineMinmaxValues = computeBaselineMinmaxValues(
                c333, c233, c323, c223, p333, p233, p323, p223);

            // A complete history requires the whole lateral 4x4 stencil.
            // Otherwise retain the baseline, including rays entering the side.
            ivec3 farCoords = sliceCoords + ivec3(${sliceOffset(-3, -3, 0, dominantAxis, directionOctant)});

            if (!validSliceCoords(farCoords)) return baselineMinmaxValues;

            ${samples.join('\n            ')}

            // Nine oldest-slice states feed four middle-slice states.
            ${firstSlice.join('\n            ')}

            ${secondSlice.join('\n            ')}

            vec3 historyMinmaxValues = computeThirdSliceMinmaxValues(
                c333, c233, c323, c223, h332, h232, h322, h222);

            return max(baselineMinmaxValues, historyMinmaxValues);
        }

        void main()
        {
            setOutput(vec4(computeFaceMinmaxValues(outputCoords()), 0.0));
        }
        `
    }
}

/**
 * Whole-tensor fixed-point propagation. Every output reads only the previous
 * tensor A, so one pass moves information across one dependency edge. This is
 * useful as a Jacobi-style reference for the swept propagation above.
 */
class IterateFaceMinmaxValuesProgram implements GPGPUProgram
{
    variableNames = ['A']
    outputShape: [number, number, number, 2, 2]
    userCode: string
    packedInputs = true
    packedOutput = true

    constructor(
        shape: [number, number, number, 2, 2],
        dominantAxis: Axis = 'z',
        directionOctant: Octant = '+++'
    ) {
        const [depth, height, width] = shape

        this.outputShape = shape
        this.userCode = `
        const float NEG_INF = -3.402823466e+38;

        const ivec3 minCoords = ivec3(0);
        const ivec3 maxCoords = ivec3(${width - 1}, ${height - 1}, ${depth - 1});

        bool validCellCoords(ivec3 cellCoords)
        {
            return 
                cellCoords.x >= minCoords.x && cellCoords.x <= maxCoords.x &&
                cellCoords.y >= minCoords.y && cellCoords.y <= maxCoords.y &&
                cellCoords.z >= minCoords.z && cellCoords.z <= maxCoords.z;
        }

        ivec3 outputCoords()
        {
            ivec5 cellCoords = getOutputCoords();
            return ivec3(cellCoords.z, cellCoords.y, cellCoords.x);
        }

        vec3 faceMinmaxValuesAt(ivec3 cellCoords)
        {
            return validCellCoords(cellCoords) ? 
                getA(cellCoords.z, cellCoords.y, cellCoords.x, 0, 0).xyz : vec3(NEG_INF);
        }

        float computeXFaceMinmaxValue(vec3 c111, vec3 c110, vec3 c101)
        {
            float minValues = min(c110.z, c101.y);
            return max(c111.x, minValues);
        }

        float computeYFaceMinmaxValue(vec3 c111, vec3 c110, vec3 c011)
        {
            float minValues = min(c110.z, c011.x);
            return max(c111.y, minValues);
        }

        float computeZFaceMinmaxValue(vec3 c111, vec3 c110, vec3 c101, vec3 c011)
        {
            float minValues = min(c110.z, min(c101.y, c011.x));
            return max(c111.z, minValues);
        }

        vec3 computeFaceMinmaxValues(vec3 c111, vec3 c110, vec3 c101, vec3 c011)
        {
            float xFaceMinmaxValue = computeXFaceMinmaxValue(c111, c110, c101);
            float yFaceMinmaxValue = computeYFaceMinmaxValue(c111, c110, c011);
            float zFaceMinmaxValue = computeZFaceMinmaxValue(c111, c110, c101, c011);

            return vec3(xFaceMinmaxValue, yFaceMinmaxValue, zFaceMinmaxValue);
        }

        vec3 computeFaceMinmaxValues(ivec3 cellCoords)
        {
            vec3 c111 = faceMinmaxValuesAt(cellCoords + ivec3(${cellOffset( 0,  0,  0, dominantAxis, directionOctant)}));
            vec3 c011 = faceMinmaxValuesAt(cellCoords + ivec3(${cellOffset(-1,  0,  0, dominantAxis, directionOctant)}));
            vec3 c101 = faceMinmaxValuesAt(cellCoords + ivec3(${cellOffset( 0, -1,  0, dominantAxis, directionOctant)}));
            vec3 c110 = faceMinmaxValuesAt(cellCoords + ivec3(${cellOffset( 0,  0, -1, dominantAxis, directionOctant)}));

            vec3 faceMinmaxValues = computeFaceMinmaxValues(c111, c110, c101, c011);

            return faceMinmaxValues;
        }

        void main()
        {
            setOutput(vec4(computeFaceMinmaxValues(outputCoords()), 0.0));
        }
        `
    }
}

/**
 * Compares face maxima against propagated bottlenecks. A face is shadowed when
 * the remaining margin is within tolerance, preserving conservative rejection.
 */
class ComputeFaceShadowsProgram implements GPGPUProgram
{
    variableNames = ['A', 'B']
    outputShape: [number, number, number, 2, 2]
    userCode: string
    packedInputs = true
    packedOutput = true
    customUniforms = [{ name: 'tolerance', type: 'float' as const }]

    constructor(
        shape: [number, number, number, 2, 2],
        dominantAxis: Axis = 'z',
        directionOctant: Octant = '+++'
    ) {
        const [depth, height, width] = shape

        this.outputShape = shape
        this.userCode = `
        const float NEG_INF = -3.402823466e+38;

        const ivec3 minCoords = ivec3(0);
        const ivec3 maxCoords = ivec3(${width - 1}, ${height - 1}, ${depth - 1});

        bool validCellCoords(ivec3 cellCoords)
        {
            return 
                cellCoords.x >= minCoords.x && cellCoords.x <= maxCoords.x &&
                cellCoords.y >= minCoords.y && cellCoords.y <= maxCoords.y &&
                cellCoords.z >= minCoords.z && cellCoords.z <= maxCoords.z;
        }

        ivec3 outputCoords()
        {
            ivec5 cellCoords = getOutputCoords();
            return ivec3(cellCoords.z, cellCoords.y, cellCoords.x);
        }

        vec3 faceMaxValuesAt(ivec3 cellCoords)
        {
            return getA(cellCoords.z, cellCoords.y, cellCoords.x, 0, 0).xyz;
        }

        vec3 faceMinmaxValuesAt(ivec3 cellCoords)
        {
            return validCellCoords(cellCoords) ? 
                getB(cellCoords.z, cellCoords.y, cellCoords.x, 0, 0).xyz : vec3(NEG_INF);
        }

        float computeXFaceMargin(vec3 c111, vec3 c110, vec3 c101)
        {
            float minValues = min(c110.z, c101.y);
            return c111.x - minValues;
        }

        float computeYFaceMargin(vec3 c111, vec3 c110, vec3 c011)
        {
            float minValues = min(c110.z, c011.x);
            return c111.y - minValues;
        }

        float computeZFaceMargin(vec3 c111, vec3 c110, vec3 c101, vec3 c011)
        {
            float minValues = min(c110.z, min(c101.y, c011.x));
            return c111.z - minValues;
        }

        vec3 computeFaceMargins(vec3 c111, vec3 c110, vec3 c101, vec3 c011)
        {
            float xFaceMargin = computeXFaceMargin(c111, c110, c101);
            float yFaceMargin = computeYFaceMargin(c111, c110, c011);
            float zFaceMargin = computeZFaceMargin(c111, c110, c101, c011);

            return vec3(xFaceMargin, yFaceMargin, zFaceMargin);
        }

        bvec3 computeFaceShadows(ivec3 cellCoords)
        {
            vec3 c111 =    faceMaxValuesAt(cellCoords + ivec3(${cellOffset( 0,  0,  0, dominantAxis, directionOctant)}));
            vec3 c110 = faceMinmaxValuesAt(cellCoords + ivec3(${cellOffset( 0,  0, -1, dominantAxis, directionOctant)}));
            vec3 c101 = faceMinmaxValuesAt(cellCoords + ivec3(${cellOffset( 0, -1,  0, dominantAxis, directionOctant)}));
            vec3 c011 = faceMinmaxValuesAt(cellCoords + ivec3(${cellOffset(-1,  0,  0, dominantAxis, directionOctant)}));

            vec3 faceMargins = computeFaceMargins(c111, c110, c101, c011);

            return lessThanEqual(faceMargins, vec3(tolerance));
        }

        void main()
        {
            setOutput(vec4(computeFaceShadows(outputCoords()), 0.0));
        }
        `
    }
}

/**
 * Compact face-shadow variant that compares each face against its direct
 * propagated neighbor lane. Kept beside the expanded version for experiments.
 */
class ComputeFaceShadowsProgram2 implements GPGPUProgram
{
    variableNames = ['A', 'B']
    outputShape: [number, number, number, 2, 2]
    userCode: string
    packedInputs = true
    packedOutput = true
    customUniforms = [{ name: 'tolerance', type: 'float' as const }]

    constructor(
        shape: [number, number, number, 2, 2],
        dominantAxis: Axis = 'z',
        directionOctant: Octant = '+++'
    ) {
        const [depth, height, width, ] = shape

        this.outputShape = shape
        this.userCode = `
        const float NEG_INF = -3.402823466e+38;

        const ivec3 minCoords = ivec3(0);
        const ivec3 maxCoords = ivec3(${width - 1}, ${height - 1}, ${depth - 1});

        bool validCellCoords(ivec3 cellCoords)
        {
            return 
                cellCoords.x >= minCoords.x && cellCoords.x <= maxCoords.x &&
                cellCoords.y >= minCoords.y && cellCoords.y <= maxCoords.y &&
                cellCoords.z >= minCoords.z && cellCoords.z <= maxCoords.z;
        }

        ivec3 outputCoords()
        {
            ivec5 cellCoords = getOutputCoords();
            return ivec3(cellCoords.z, cellCoords.y, cellCoords.x);
        }

        vec3 faceMaxValuesAt(ivec3 cellCoords)
        {
            return getA(cellCoords.z, cellCoords.y, cellCoords.x, 0, 0).xyz;
        }

        vec3 faceMinmaxValuesAt(ivec3 cellCoords)
        {
            return validCellCoords(cellCoords) ? 
                getB(cellCoords.z, cellCoords.y, cellCoords.x, 0, 0).xyz : vec3(NEG_INF);
        }

        bvec3 computeFaceShadows(ivec3 cellCoords)
        {
            vec3 c111 =    faceMaxValuesAt(cellCoords + ivec3(${cellOffset( 0,  0,  0, dominantAxis, directionOctant)}));
            vec3 c011 = faceMinmaxValuesAt(cellCoords + ivec3(${cellOffset(-1,  0,  0, dominantAxis, directionOctant)}));
            vec3 c101 = faceMinmaxValuesAt(cellCoords + ivec3(${cellOffset( 0, -1,  0, dominantAxis, directionOctant)}));
            vec3 c110 = faceMinmaxValuesAt(cellCoords + ivec3(${cellOffset( 0,  0, -1, dominantAxis, directionOctant)}));

            vec3 faceMargins = c111 - vec3(c011.x, c101.y, c110.z);

            return lessThanEqual(faceMargins, vec3(tolerance));
        }

        void main()
        {   
            setOutput(vec4(computeFaceShadows(outputCoords()), 0.0));
        }
        `
    }
}

/**
 * Converts forward cell rejections into reverse-pass face holes.
 */
class ComputeFaceHolesProgram implements GPGPUProgram
{
    variableNames = ['A']
    outputShape: [number, number, number, 2, 2]
    userCode: string
    packedInputs = false
    packedOutput = true

    constructor(
        shape: [number, number, number],
        dominantAxis: Axis = 'z',
        directionOctant: Octant = '+++'
    ) {
        const [depth, height, width] = shape

        this.outputShape = [depth, height, width, 2, 2]
        this.userCode = `
        const ivec3 minCoords = ivec3(0);
        const ivec3 maxCoords = ivec3(${width - 1}, ${height - 1}, ${depth - 1});

        bool validCellCoords(ivec3 cellCoords)
        {
            return 
                cellCoords.x >= minCoords.x && cellCoords.x <= maxCoords.x &&
                cellCoords.y >= minCoords.y && cellCoords.y <= maxCoords.y &&
                cellCoords.z >= minCoords.z && cellCoords.z <= maxCoords.z;
        }

        ivec3 outputCoords()
        {
            ivec5 cellCoords = getOutputCoords();
            return ivec3(cellCoords.z, cellCoords.y, cellCoords.x);
        }

        bool cellShadow(ivec3 cellCoords)
        {
            cellCoords = clamp(cellCoords, minCoords, maxCoords);
            return getA(cellCoords.z, cellCoords.y, cellCoords.x) > 0.5;
        }

        bvec3 computeFaceHoles(ivec3 cellCoords)
        {
            bool c000 = cellShadow(cellCoords + ivec3(${cellOffset(0, 0, 0, dominantAxis, directionOctant)}));
            return bvec3(c000);
        }

        void main()
        {
            setOutput(vec4(computeFaceHoles(outputCoords()), 1.0));
        }
        `
    }
}

/**
 * Promotes face shadows to cell shadows. A cell is rejected only when all three
 * oriented faces are shadowed.
 */
class ComputeCellShadowsProgram implements GPGPUProgram
{
    variableNames = ['A']
    outputShape: [number, number, number]
    userCode: string
    packedInputs = true
    packedOutput = false

    constructor(
        shape: [number, number, number, 2, 2],
        dominantAxis: Axis = 'z',
        directionOctant: Octant = '+++'
    ) {
        const [depth, height, width, ] = shape

        this.outputShape = [depth, height, width]
        this.userCode = `
        const ivec3 minCoords = ivec3(0);
        const ivec3 maxCoords = ivec3(${width - 1}, ${height - 1}, ${depth - 1});

        bool validCellCoords(ivec3 cellCoords)
        {
            return 
                cellCoords.x >= minCoords.x && cellCoords.x <= maxCoords.x &&
                cellCoords.y >= minCoords.y && cellCoords.y <= maxCoords.y &&
                cellCoords.z >= minCoords.z && cellCoords.z <= maxCoords.z;
        }

        ivec3 outputCoords()
        {
            ivec3 cellCoords = getOutputCoords();
            return ivec3(cellCoords.z, cellCoords.y, cellCoords.x);
        }

        bvec3 faceShadowsAt(ivec3 cellCoords)
        {
            return greaterThan(getA(cellCoords.z, cellCoords.y, cellCoords.x, 0, 0).xyz, vec3(0.5));
        }

        bool computeCellShadow(ivec3 cellCoords)
        {
            bvec3 faceShadows = faceShadowsAt(cellCoords);
            return all(faceShadows);
        }

        void main()
        {   
            setOutput(float(computeCellShadow(outputCoords())));
        }
        `
    }
}

function hollowFaceMinValues(
    faceMinValues: tf.Tensor5D,
    faceHoles: tf.Tensor5D,
    dominantAxis: Axis,
    directionOctant: Octant,
    verbose: boolean = false
): tf.Tensor5D  
{
    const shape = faceMinValues.shape as [number, number, number, 2, 2]
    const program = new HollowFaceMinValuesProgram(shape, dominantAxis, directionOctant)
    const hollowFaceMinima = runWebGLProgram(program, [faceMinValues, faceHoles], 'float32', [], true) 
    if (verbose) logMean3d('hollowFaceMinima', hollowFaceMinima)

    return hollowFaceMinima as tf.Tensor5D
}

function computeFaceMinValues(
    volume: tf.Tensor3D,
    dominantAxis: Axis,
    directionOctant: Octant,
    verbose: boolean = false
): tf.Tensor5D
{
    const shape = volume.shape
    const program = new ComputeFaceMinValuesProgram(shape, dominantAxis, directionOctant)
    const faceMinValues = runWebGLProgram(program, [volume], 'float32', [], true) 
    if (verbose) logMean3d('faceMinValues', faceMinValues)

    return faceMinValues as tf.Tensor5D
}

/**
 * Ordered sweep with a rolling three-slice raw history.
 * The first two updates use the one-slice recurrence. Later updates fuse that
 * baseline and the three-slice refinement into one pass. Both use strengthened
 * propagated values from earlier slices; raw face minima are never overwritten.
 */
function propagateFaceMinmaxValues(
    faceMinValues: tf.Tensor5D,
    dominantAxis: Axis,
    directionOctant: Octant,
    verbose: boolean = false
): tf.Tensor5D
{
    const { permute, reverse } = su.dominantAxisOctantToPermuteReverse(dominantAxis, directionOctant)
    const dimension = permute[0]
    const backwards = reverse.includes(dimension)

    const rawSlices: Array<tf.Tensor | null> = unstack3dPacked(faceMinValues, dimension)
    const slices: tf.Tensor[] = []

    try
    {
        const shape = rawSlices[0]!.shape as [number, number, number, 2, 2]
        const propagate = new PropagateFaceMinmaxValuesProgram(shape, dominantAxis, directionOctant)
        const hasHistory = rawSlices.length >= 4 && shape.slice(0, 3).every((size, axis) => axis === dimension || size >= 4)
        const propagateThreeSlices = hasHistory ?
            new PropagateFaceMinmaxValuesThreeSlicesProgram(shape, dominantAxis, directionOctant) : null

        const first = backwards ? rawSlices.length - 1 : 0
        const step = backwards ? -1 : 1

        for (let n = 0; n < rawSlices.length; n += 1)
        {
            const i = first + n * step

            if (n === 0)
            {
                slices[i] = rawSlices[i]!.clone()
            }
            else if (n < 3 || propagateThreeSlices === null)
            {
                slices[i] = runWebGLProgram(
                    propagate, [rawSlices[i]!, slices[i-step]], 'float32', [[i]], true)
            }
            else
            {
                slices[i] = runWebGLProgram(propagateThreeSlices, [
                    rawSlices[i]!, rawSlices[i-step]!, rawSlices[i-2*step]!,
                    slices[i-3*step], slices[i-step],
                ], 'float32', [], true)
            }

            // This raw slice cannot participate in any later three-slice window.
            if (n >= 2)
            {
                const oldest = i - 2 * step
                tf.dispose(rawSlices[oldest]!)
                rawSlices[oldest] = null
            }
        }

        const faceMinmaxValues = stack3dPacked(slices, dimension)
        if (verbose) logMean3d('faceMinmaxValues', faceMinmaxValues)

        return faceMinmaxValues as tf.Tensor5D
    }
    finally
    {
        tf.dispose(rawSlices.filter((slice): slice is tf.Tensor => slice !== null))
        tf.dispose(slices)
    }
}

/**
 * Reference path: repeated whole-volume updates from old tensor to new tensor.
 * The dependency graph spans all three axes, so the safe finite count is the
 * face-lattice diameter rather than only the dominant-axis length.
 */
function iterateFaceMinmaxValues(
    faceMinValues: tf.Tensor5D,
    dominantAxis: Axis,
    directionOctant: Octant,
    verbose: boolean = false
): tf.Tensor5D
{    
    const shape = faceMinValues.shape as [number, number, number, 2, 2]
    const iterate = new IterateFaceMinmaxValuesProgram(shape, dominantAxis, directionOctant)

    const [depth, height, width] = shape
    const dimension = su.axisToDimension(dominantAxis)
    const iterations = depth + height + width - 3

    let prev = faceMinValues.clone() 

    for (let i = 0; i < iterations; i += 1)
    {
        const next = runWebGLProgram(iterate, [prev], 'float32', [], true)
        tf.dispose(prev)
        prev = next as tf.Tensor5D
    }

    const faceMinmaxValues = prev
    if (verbose) logMean3d('faceMinmaxValues', faceMinmaxValues)

    return faceMinmaxValues as tf.Tensor5D
}

function computeFaceMaxValues(
    volume: tf.Tensor3D,
    dominantAxis: Axis,
    directionOctant: Octant,
    verbose: boolean = false
): tf.Tensor5D
{
    const shape = volume.shape
    const program = new ComputeFaceMaxValuesProgram(shape, dominantAxis, directionOctant)
    const faceMaxValues = runWebGLProgram(program, [volume], 'float32', [], true) 
    if (verbose) logMean3d('faceMaxValues', faceMaxValues)

    return faceMaxValues as tf.Tensor5D
}

function computeFaceShadows(
    faceMaxValues: tf.Tensor5D,
    faceMinmaxValues: tf.Tensor5D,
    dominantAxis: Axis,
    directionOctant: Octant,
    tolerance: number,
    verbose: boolean = false
): tf.Tensor5D
{
    const shape = faceMaxValues.shape as [number, number, number, 2, 2]
    const program = new ComputeFaceShadowsProgram(shape, dominantAxis, directionOctant)
    const faceShadows = runWebGLProgram(program, [faceMaxValues, faceMinmaxValues], 'bool', [[tolerance]], true) 
    if (verbose) logMean3d('faceShadows', faceShadows)

    return faceShadows as tf.Tensor5D
}

function computeCellShadows(
    faceShadows: tf.Tensor5D,
    dominantAxis: Axis,
    directionOctant: Octant,
    verbose: boolean = false
): tf.Tensor3D
{
    const shape = faceShadows.shape as [number, number, number, 2, 2]
    const program = new ComputeCellShadowsProgram(shape, dominantAxis, directionOctant)
    const cellShadows = runWebGLProgram(program, [faceShadows], 'bool', [], true) 
    if (verbose) logMean3d('cellShadows', cellShadows)

    return cellShadows as tf.Tensor3D
}

function computeFaceHoles(
    cellShadows: tf.Tensor3D,
    dominantAxis: Axis,
    directionOctant: Octant,
    verbose: boolean = false
): tf.Tensor5D
{
    const shape = cellShadows.shape
    const program = new ComputeFaceHolesProgram(shape, dominantAxis, directionOctant)
    const faceHoles = runWebGLProgram(program, [cellShadows], 'bool', [], true) 
    if (verbose) logMean3d('faceHoles', faceHoles)

    return faceHoles as tf.Tensor5D
}

export function computeUnidirectionalShadowMap(
    volume: tf.Tensor3D,
    dominantAxis: Axis,
    directionOctant: Octant,
    errorTolerance: number,
    blockSize: number,
    verbose: boolean = false
): tf.Tensor3D
{
    const faceMinValues = computeFaceMinValues(volume, dominantAxis, directionOctant, verbose)
    const faceMinmaxValues = propagateFaceMinmaxValues(faceMinValues, dominantAxis, directionOctant, verbose)
    tf.dispose(faceMinValues)
    
    const faceMaxValues = computeFaceMaxValues(volume, dominantAxis, directionOctant, verbose)
    const faceShadows = computeFaceShadows(faceMaxValues, faceMinmaxValues, dominantAxis, directionOctant, errorTolerance, verbose)
    tf.dispose([faceMinmaxValues, faceMaxValues])

    const cellShadows = computeCellShadows(faceShadows, dominantAxis, directionOctant, verbose)
    tf.dispose(faceShadows)

    if (blockSize === 1) 
        return cellShadows

    const blockShadows = minPool3d(cellShadows, blockSize, blockSize, 0, 'ceil') 
    tf.dispose(cellShadows)
    if (verbose) logMean3d('blockShadows', blockShadows)
    
    return blockShadows
}

export function computeBidirectionalShadowMap(
    volume: tf.Tensor3D,
    dominantAxis: Axis,
    directionOctant: Octant,
    errorTolerance: number,
    blockSize: number,
    verbose: boolean = false
): tf.Tensor3D
{   
    // Forward
    const forwardOctant = directionOctant
    const forwardFaceMinValues = computeFaceMinValues(volume, dominantAxis, forwardOctant, verbose)
    const forwardFaceMinmaxValues = propagateFaceMinmaxValues(forwardFaceMinValues, dominantAxis, forwardOctant, verbose)
    tf.dispose(forwardFaceMinValues)
    
    const forwardFaceMaxValues = computeFaceMaxValues(volume, dominantAxis, forwardOctant, verbose)
    const forwardFaceShadows = computeFaceShadows(forwardFaceMaxValues, forwardFaceMinmaxValues, dominantAxis, forwardOctant, errorTolerance, verbose)
    tf.dispose([forwardFaceMinmaxValues, forwardFaceMaxValues])

    const forwardCellShadows = computeCellShadows(forwardFaceShadows, dominantAxis, forwardOctant, verbose)
    tf.dispose(forwardFaceShadows)

    // Backward
    const backwardOctant = su.reverseOctant(directionOctant)
    const backwardFaceHoles = computeFaceHoles(forwardCellShadows, dominantAxis, backwardOctant, verbose)

    const backwardFaceMinValues = computeFaceMinValues(volume, dominantAxis, backwardOctant, verbose)
    const backwardHollowFaceMinValues = hollowFaceMinValues(backwardFaceMinValues, backwardFaceHoles, dominantAxis, backwardOctant, verbose)
    tf.dispose([backwardFaceMinValues, backwardFaceHoles])

    const backwardFaceMinmaxValues = propagateFaceMinmaxValues(backwardHollowFaceMinValues, dominantAxis, backwardOctant, verbose)
    tf.dispose(backwardHollowFaceMinValues)
    
    const backwardFaceMaxValues = computeFaceMaxValues(volume, dominantAxis, backwardOctant, verbose)
    const backwardFaceShadows = computeFaceShadows(backwardFaceMaxValues, backwardFaceMinmaxValues, dominantAxis, backwardOctant, errorTolerance, verbose)
    tf.dispose([backwardFaceMinmaxValues, backwardFaceMaxValues])

    const backwardCellShadows = computeCellShadows(backwardFaceShadows, dominantAxis, backwardOctant, verbose)
    tf.dispose(backwardFaceShadows)

    // Bidirectional 
    const bidirectionalCellShadows = tf.logicalOr(forwardCellShadows, backwardCellShadows) as tf.Tensor3D
    tf.dispose([forwardCellShadows, backwardCellShadows])
    if (verbose) logMean3d('bidirectionalCellShadows', bidirectionalCellShadows)

    if (blockSize === 1) 
        return bidirectionalCellShadows

    const bidirectionalBlockShadows = minPool3d(bidirectionalCellShadows, blockSize, blockSize, 0, 'ceil') 
    tf.dispose(bidirectionalCellShadows)
    if (verbose) logMean3d('bidirectionalBlockShadows', bidirectionalBlockShadows)
    
    return bidirectionalBlockShadows
}

// Using the old iterate method for comparison with the new propagate method. 
export function computeUnidirectionalShadowMap2(
    volume: tf.Tensor3D,
    dominantAxis: Axis,
    directionOctant: Octant,
    errorTolerance: number,
    blockSize: number,
    verbose: boolean = false
): tf.Tensor3D
{
    const faceMinValues = computeFaceMinValues(volume, dominantAxis, directionOctant, verbose)
    const faceMinmaxValues = iterateFaceMinmaxValues(faceMinValues, dominantAxis, directionOctant, verbose)
    tf.dispose(faceMinValues)
    
    const faceMaxValues = computeFaceMaxValues(volume, dominantAxis, directionOctant, verbose)
    const faceShadows = computeFaceShadows(faceMaxValues, faceMinmaxValues, dominantAxis, directionOctant, errorTolerance, verbose)
    tf.dispose([faceMinmaxValues, faceMaxValues])

    const cellShadows = computeCellShadows(faceShadows, dominantAxis, directionOctant, verbose)
    tf.dispose(faceShadows)

    if (blockSize === 1) 
        return cellShadows

    const blockShadows = minPool3d(cellShadows, blockSize, blockSize, 0, 'ceil') 
    tf.dispose(cellShadows)
    if (verbose) logMean3d('blockShadows', blockShadows)
    
    return blockShadows
}

export function computeBidirectionalShadowMap2(
    volume: tf.Tensor3D,
    dominantAxis: Axis,
    directionOctant: Octant,
    errorTolerance: number,
    blockSize: number,
    verbose: boolean = false
): tf.Tensor3D
{   
    // Forward
    const forwardOctant = directionOctant
    const forwardFaceMinValues = computeFaceMinValues(volume, dominantAxis, forwardOctant, verbose)
    const forwardFaceMinmaxValues = iterateFaceMinmaxValues(forwardFaceMinValues, dominantAxis, forwardOctant, verbose)
    tf.dispose(forwardFaceMinValues)
    
    const forwardFaceMaxValues = computeFaceMaxValues(volume, dominantAxis, forwardOctant, verbose)
    const forwardFaceShadows = computeFaceShadows(forwardFaceMaxValues, forwardFaceMinmaxValues, dominantAxis, forwardOctant, errorTolerance, verbose)
    tf.dispose([forwardFaceMinmaxValues, forwardFaceMaxValues])

    const forwardCellShadows = computeCellShadows(forwardFaceShadows, dominantAxis, forwardOctant, verbose)
    tf.dispose(forwardFaceShadows)

    // Backward
    const backwardOctant = su.reverseOctant(directionOctant)
    const backwardFaceHoles = computeFaceHoles(forwardCellShadows, dominantAxis, backwardOctant, verbose)

    const backwardFaceMinValues = computeFaceMinValues(volume, dominantAxis, backwardOctant, verbose)
    const backwardHollowFaceMinValues = hollowFaceMinValues(backwardFaceMinValues, backwardFaceHoles, dominantAxis, backwardOctant, verbose)
    tf.dispose([backwardFaceMinValues, backwardFaceHoles])

    const backwardFaceMinmaxValues = iterateFaceMinmaxValues(backwardHollowFaceMinValues, dominantAxis, backwardOctant, verbose)
    tf.dispose(backwardHollowFaceMinValues)
    
    const backwardFaceMaxValues = computeFaceMaxValues(volume, dominantAxis, backwardOctant, verbose)
    const backwardFaceShadows = computeFaceShadows(backwardFaceMaxValues, backwardFaceMinmaxValues, dominantAxis, backwardOctant, errorTolerance, verbose)
    tf.dispose([backwardFaceMinmaxValues, backwardFaceMaxValues])

    const backwardCellShadows = computeCellShadows(backwardFaceShadows, dominantAxis, backwardOctant, verbose)
    tf.dispose(backwardFaceShadows)

    // Bidirectional 
    const bidirectionalCellShadows = tf.logicalOr(forwardCellShadows, backwardCellShadows) as tf.Tensor3D
    tf.dispose([forwardCellShadows, backwardCellShadows])
    if (verbose) logMean3d('bidirectionalCellShadows', bidirectionalCellShadows)

    if (blockSize === 1) 
        return bidirectionalCellShadows

    const bidirectionalBlockShadows = minPool3d(bidirectionalCellShadows, blockSize, blockSize, 0, 'ceil') 
    tf.dispose(bidirectionalCellShadows)
    if (verbose) logMean3d('bidirectionalBlockShadows', bidirectionalBlockShadows)
    
    return bidirectionalBlockShadows
}


import * as tf from '@tensorflow/tfjs'
import * as su from '../../Utils/ShadowMapUtils'
import type { GPGPUProgram, MathBackendWebGL } from '@tensorflow/tfjs-backend-webgl'
import { unstack3dPacked } from './unstack3dPacked'
import { stack3dPacked } from './stack3dPacked'
import { minPool3d } from './pool3d'
import type { Octant, Axis } from '../../Utils/ShadowMapUtils'

/**
 * Three-slice face propagation for directional MIP shadow maps.
 * The default unidirectional and bidirectional exports use the ordered sweep.
 * The exports ending in 2 expose the original whole-volume iterative method.
 *
 * A ray in canonical direction (a,b,1), 0 <= a,b <= 1, crosses at most one
 * X and one Y plane per open slab. Four packed bounds on each Z+ face carry
 * the 16 strict three-slab exclusions through overlapping windows. Exterior
 * cells supply no prior occluder. The removal test uses the original XYZ face
 * layout, tolerance and hollowing rule.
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
 * Logs the mean over spatial axes without downloading the full tensor.
 */
function logMean3d(name: string, tensor: tf.Tensor): void
{
    const axes = [0, 1, 2]
    const mean = tf.tidy(() =>
    {
        if (tensor.rank !== 5 || tensor.dtype !== 'float32')
            return tensor.mean(axes).dataSync()

        // A removed face has no sample. An entirely empty lane has no mean.
        const faces = tensor.reshape([-1, 2, 2])
        const valid = faces.greater(-3.402823466e+38)
        const values = tf.where(valid, faces, tf.scalar(0))
        return values.sum([0]).div(valid.sum([0])).dataSync()
    })

    console.log(name, tensor.rank === 5 ? mean.slice(0, 3) : mean)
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
        shape: [number, number, number, 2, 2]
    ) 
    {
        this.outputShape = shape
        this.userCode = `
        const float NEG_INF = -3.402823466e+38;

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
 * Three-slice crossing rules in the canonical (a,b,1) cluster.
 *
 * Per completed slab the lateral word is empty, X, Y, XY or YX. A history
 * ending in Y followed by YX cannot continue with X. By symmetry, one
 * ending in X followed by XY cannot continue with Y. Here "ending in"
 * refers to the oldest slab, and "continue with" to the first crossing
 * of the newest slab. These two rules exclude 16 of the 225 face routes.
 *
 * A is this slice's raw XYZ face minima. B is the preceding slice's history
 * on Z+. Each packed lane stores a minimum of path maxima over one group:
 *   x  histories compatible with a next word starting in X
 *   y  histories compatible with a next word starting in Y
 *   z  histories whose last slab word is empty or ends in X
 *   w  histories whose last slab word is empty or ends in Y
 * Every history belongs to x or y, so min(x,y) is the unrestricted bound.
 */
class PropagateFaceMinmaxValuesThreeSlicesProgram implements GPGPUProgram
{
    variableNames = ['A', 'B']
    outputShape: [number, number, number, 2, 2]
    userCode: string
    packedInputs = true
    packedOutput = true
    customUniforms = [{ name: 'firstSlice', type: 'int' as const }]

    constructor(
        shape: [number, number, number, 2, 2],
        dominantAxis: Axis = 'z',
        directionOctant: Octant = '+++'
    ) {
        const [depth, height, width] = shape

        this.outputShape = shape
        this.userCode = `
        const float NEG_INF = -3.402823466e+38;
        const ivec3 size = ivec3(${width}, ${height}, ${depth});
        const ivec3 offsetX = ivec3(${cellOffset(-1, 0, 0, dominantAxis, directionOctant)});
        const ivec3 offsetY = ivec3(${cellOffset(0, -1, 0, dominantAxis, directionOctant)});

        bool validSliceCoords(ivec3 p)
        {
            return all(greaterThanEqual(p, ivec3(0))) && all(lessThan(p, size));
        }

        vec3 faceMinValuesAt(ivec3 p)
        {
            return validSliceCoords(p) ? getA(p.z, p.y, p.x, 0, 0).xyz : vec3(NEG_INF);
        }

        vec4 faceHistoryAt(ivec3 p)
        {
            return validSliceCoords(p) ? getB(p.z, p.y, p.x, 0, 0) : vec4(NEG_INF);
        }

        vec4 computeFaceHistory(ivec3 p)
        {
            float zFace = getA(p.z, p.y, p.x, 0, 0).z;
            if (firstSlice != 0) return vec4(zFace);

            vec3 c011 = faceMinValuesAt(p + offsetX);
            vec3 c101 = faceMinValuesAt(p + offsetY);
            vec3 c001 = faceMinValuesAt(p + offsetX + offsetY);

            vec4 h110 = getB(p.z, p.y, p.x, 0, 0);
            vec4 h010 = faceHistoryAt(p + offsetX);
            vec4 h100 = faceHistoryAt(p + offsetY);
            vec4 h000 = faceHistoryAt(p + offsetX + offsetY);

            // Five ways to reach this Z+ face, grouped by this slab's word.
            float direct = min(h110.x, h110.y);
            float viaX = max(c011.x, h010.x);
            float viaY = max(c101.y, h100.y);
            float crossXY = max(c001.x, c101.y);
            float crossYX = max(c001.y, c011.x);
            float viaXY = max(crossXY, h000.x);
            float viaYX = max(crossYX, h000.y);

            // A following X restricts only YX. Its source must end in X or
            // be empty (h000.z), which already permits this word's first Y.
            // A following Y imposes the symmetric restriction on XY.
            float single = min(direct, min(viaX, viaY));
            float nextX = min(single, min(viaXY, max(crossYX, h000.z)));
            float nextY = min(single, min(max(crossXY, h000.w), viaYX));
            float endX = min(direct, min(viaX, viaYX));
            float endY = min(direct, min(viaY, viaXY));

            return max(vec4(zFace), vec4(nextX, nextY, endX, endY));
        }

        void main()
        {
            ivec5 c = getOutputCoords();
            setOutput(computeFaceHistory(ivec3(c.z, c.y, c.x)));
        }
        `
    }
}

/**
 * Recover the ordinary XYZ face bounds used by the shadow classifier.
 * X+ is reached by X or YX, Y+ by Y or XY. B already contains the bound
 * on Z+ for the current cell. Outside the grid a ray has no prior samples.
 */
class ResolveFaceMinmaxValuesProgram implements GPGPUProgram
{
    variableNames = ['A', 'B']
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
        const ivec3 size = ivec3(${width}, ${height}, ${depth});
        const ivec3 offsetX = ivec3(${cellOffset(-1, 0, 0, dominantAxis, directionOctant)});
        const ivec3 offsetY = ivec3(${cellOffset(0, -1, 0, dominantAxis, directionOctant)});
        const ivec3 offsetZ = ivec3(${cellOffset(0, 0, -1, dominantAxis, directionOctant)});

        bool validCellCoords(ivec3 p)
        {
            return all(greaterThanEqual(p, ivec3(0))) && all(lessThan(p, size));
        }

        vec3 faceMinValuesAt(ivec3 p)
        {
            return validCellCoords(p) ? getA(p.z, p.y, p.x, 0, 0).xyz : vec3(NEG_INF);
        }

        vec2 faceHistoryAt(ivec3 p)
        {
            return validCellCoords(p) ? getB(p.z, p.y, p.x, 0, 0).xy : vec2(NEG_INF);
        }

        vec3 computeFaceMinmaxValues(ivec3 p)
        {
            vec3 c111 = getA(p.z, p.y, p.x, 0, 0).xyz;
            vec3 c011 = faceMinValuesAt(p + offsetX);
            vec3 c101 = faceMinValuesAt(p + offsetY);

            vec2 h111 = getB(p.z, p.y, p.x, 0, 0).xy;
            vec2 h110 = faceHistoryAt(p + offsetZ);
            vec2 h010 = faceHistoryAt(p + offsetZ + offsetX);
            vec2 h100 = faceHistoryAt(p + offsetZ + offsetY);

            float xMinValues = min(h110.x, max(c101.y, h100.y));
            float yMinValues = min(h110.y, max(c011.x, h010.x));

            return vec3(max(c111.x, xMinValues), max(c111.y, yMinValues), min(h111.x, h111.y));
        }

        void main()
        {
            ivec5 c = getOutputCoords();
            setOutput(vec4(computeFaceMinmaxValues(ivec3(c.z, c.y, c.x)), 0.0));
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
 * the margin computed by the original classifier is within tolerance.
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
        shape: [number, number, number]
    ) {
        const [depth, height, width] = shape

        this.outputShape = [depth, height, width, 2, 2]
        this.userCode = `
        ivec3 outputCoords()
        {
            ivec5 cellCoords = getOutputCoords();
            return ivec3(cellCoords.z, cellCoords.y, cellCoords.x);
        }

        bool cellShadow(ivec3 cellCoords)
        {
            return getA(cellCoords.z, cellCoords.y, cellCoords.x) > 0.5;
        }

        bvec3 computeFaceHoles(ivec3 cellCoords)
        {
            bool c000 = cellShadow(cellCoords);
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
        shape: [number, number, number, 2, 2]
    ) {
        const [depth, height, width, ] = shape

        this.outputShape = [depth, height, width]
        this.userCode = `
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
    verbose: boolean = false
): tf.Tensor5D  
{
    const shape = faceMinValues.shape as [number, number, number, 2, 2]
    const program = new HollowFaceMinValuesProgram(shape)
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
    if (volume.size === 0) throw new RangeError('Face propagation requires a nonempty volume.')

    const shape = volume.shape
    const program = new ComputeFaceMinValuesProgram(shape, dominantAxis, directionOctant)
    const faceMinValues = runWebGLProgram(program, [volume], 'float32', [], true) 
    if (verbose) logMean3d('faceMinValues', faceMinValues)

    return faceMinValues as tf.Tensor5D
}

/**
 * Sweep the finite grid in dependency order. Missing lateral predecessors
 * contribute NEG_INF, so rays entering through a side keep their in-grid
 * suffix. The first plane seeds every history group with its raw Z+ minimum.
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

    return tf.tidy(() =>
    {
        const slices = unstack3dPacked(faceMinValues, dimension)
        const sliceShape = slices[0].shape as [number, number, number, 2, 2]
        const propagate = new PropagateFaceMinmaxValuesThreeSlicesProgram(sliceShape, dominantAxis, directionOctant)

        const first = backwards ? slices.length - 1 : 0
        const step = backwards ? -1 : 1

        for (let n = 0; n < slices.length; n += 1)
        {
            const i = first + n * step
            const raw = slices[i]
            // On the first plane the shader seeds from A and reads only A.
            const previous = n === 0 ? raw : slices[i - step]
            const next = runWebGLProgram(propagate, [raw, previous], 'float32', [[n === 0 ? 1 : 0]], true)
            slices[i] = next as tf.Tensor5D
            if (raw !== faceMinValues) tf.dispose(raw)
        }

        const faceHistory = stack3dPacked(slices, dimension)
        tf.dispose(slices.filter(slice => slice !== faceHistory))

        const shape = faceMinValues.shape as [number, number, number, 2, 2]
        const resolve = new ResolveFaceMinmaxValuesProgram(shape, dominantAxis, directionOctant)
        const faceMinmaxValues = runWebGLProgram(resolve, [faceMinValues, faceHistory], 'float32', [], true)
        if (verbose) logMean3d('faceMinmaxValues', faceMinmaxValues)

        return faceMinmaxValues as tf.Tensor5D
    })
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
    verbose: boolean = false
): tf.Tensor3D
{
    const shape = faceShadows.shape as [number, number, number, 2, 2]
    const program = new ComputeCellShadowsProgram(shape)
    const cellShadows = runWebGLProgram(program, [faceShadows], 'bool', [], true) 
    if (verbose) logMean3d('cellShadows', cellShadows)

    return cellShadows as tf.Tensor3D
}

function computeFaceHoles(
    cellShadows: tf.Tensor3D,
    verbose: boolean = false
): tf.Tensor5D
{
    const shape = cellShadows.shape
    const program = new ComputeFaceHolesProgram(shape)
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
    return tf.tidy(() =>
    {
        const faceMinValues = computeFaceMinValues(volume, dominantAxis, directionOctant, verbose)
        const faceMinmaxValues = propagateFaceMinmaxValues(faceMinValues, dominantAxis, directionOctant, verbose)
        tf.dispose(faceMinValues)

        const faceMaxValues = computeFaceMaxValues(volume, dominantAxis, directionOctant, verbose)
        const faceShadows = computeFaceShadows(faceMaxValues, faceMinmaxValues, dominantAxis, directionOctant, errorTolerance, verbose)
        tf.dispose([faceMinmaxValues, faceMaxValues])

        const cellShadows = computeCellShadows(faceShadows, verbose)
        tf.dispose(faceShadows)

        if (blockSize === 1)
            return cellShadows

        const blockShadows = minPool3d(cellShadows, blockSize, blockSize, 0, 'ceil')
        tf.dispose(cellShadows)
        if (verbose) logMean3d('blockShadows', blockShadows)

        return blockShadows
    })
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
    return tf.tidy(() =>
    {
        // Forward
        const forwardOctant = directionOctant
        const forwardFaceMinValues = computeFaceMinValues(volume, dominantAxis, forwardOctant, verbose)
        const forwardFaceMinmaxValues = propagateFaceMinmaxValues(forwardFaceMinValues, dominantAxis, forwardOctant, verbose)
        tf.dispose(forwardFaceMinValues)

        const forwardFaceMaxValues = computeFaceMaxValues(volume, dominantAxis, forwardOctant, verbose)
        const forwardFaceShadows = computeFaceShadows(forwardFaceMaxValues, forwardFaceMinmaxValues, dominantAxis, forwardOctant, errorTolerance, verbose)
        tf.dispose([forwardFaceMinmaxValues, forwardFaceMaxValues])

        const forwardCellShadows = computeCellShadows(forwardFaceShadows, verbose)
        tf.dispose(forwardFaceShadows)

        // Backward
        const backwardOctant = su.reverseOctant(directionOctant)
        const backwardFaceHoles = computeFaceHoles(forwardCellShadows, verbose)

        const backwardFaceMinValues = computeFaceMinValues(volume, dominantAxis, backwardOctant, verbose)
        const backwardHollowFaceMinValues = hollowFaceMinValues(backwardFaceMinValues, backwardFaceHoles, verbose)
        tf.dispose([backwardFaceMinValues, backwardFaceHoles])

        const backwardFaceMinmaxValues = propagateFaceMinmaxValues(backwardHollowFaceMinValues, dominantAxis, backwardOctant, verbose)
        tf.dispose(backwardHollowFaceMinValues)

        const backwardFaceMaxValues = computeFaceMaxValues(volume, dominantAxis, backwardOctant, verbose)
        const backwardFaceShadows = computeFaceShadows(backwardFaceMaxValues, backwardFaceMinmaxValues, dominantAxis, backwardOctant, errorTolerance, verbose)
        tf.dispose([backwardFaceMinmaxValues, backwardFaceMaxValues])

        const backwardCellShadows = computeCellShadows(backwardFaceShadows, verbose)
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
    })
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
    return tf.tidy(() =>
    {
        const faceMinValues = computeFaceMinValues(volume, dominantAxis, directionOctant, verbose)
        const faceMinmaxValues = iterateFaceMinmaxValues(faceMinValues, dominantAxis, directionOctant, verbose)
        tf.dispose(faceMinValues)

        const faceMaxValues = computeFaceMaxValues(volume, dominantAxis, directionOctant, verbose)
        const faceShadows = computeFaceShadows(faceMaxValues, faceMinmaxValues, dominantAxis, directionOctant, errorTolerance, verbose)
        tf.dispose([faceMinmaxValues, faceMaxValues])

        const cellShadows = computeCellShadows(faceShadows, verbose)
        tf.dispose(faceShadows)

        if (blockSize === 1)
            return cellShadows

        const blockShadows = minPool3d(cellShadows, blockSize, blockSize, 0, 'ceil')
        tf.dispose(cellShadows)
        if (verbose) logMean3d('blockShadows', blockShadows)

        return blockShadows
    })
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
    return tf.tidy(() =>
    {
        // Forward
        const forwardOctant = directionOctant
        const forwardFaceMinValues = computeFaceMinValues(volume, dominantAxis, forwardOctant, verbose)
        const forwardFaceMinmaxValues = iterateFaceMinmaxValues(forwardFaceMinValues, dominantAxis, forwardOctant, verbose)
        tf.dispose(forwardFaceMinValues)

        const forwardFaceMaxValues = computeFaceMaxValues(volume, dominantAxis, forwardOctant, verbose)
        const forwardFaceShadows = computeFaceShadows(forwardFaceMaxValues, forwardFaceMinmaxValues, dominantAxis, forwardOctant, errorTolerance, verbose)
        tf.dispose([forwardFaceMinmaxValues, forwardFaceMaxValues])

        const forwardCellShadows = computeCellShadows(forwardFaceShadows, verbose)
        tf.dispose(forwardFaceShadows)

        // Backward
        const backwardOctant = su.reverseOctant(directionOctant)
        const backwardFaceHoles = computeFaceHoles(forwardCellShadows, verbose)

        const backwardFaceMinValues = computeFaceMinValues(volume, dominantAxis, backwardOctant, verbose)
        const backwardHollowFaceMinValues = hollowFaceMinValues(backwardFaceMinValues, backwardFaceHoles, verbose)
        tf.dispose([backwardFaceMinValues, backwardFaceHoles])

        const backwardFaceMinmaxValues = iterateFaceMinmaxValues(backwardHollowFaceMinValues, dominantAxis, backwardOctant, verbose)
        tf.dispose(backwardHollowFaceMinValues)

        const backwardFaceMaxValues = computeFaceMaxValues(volume, dominantAxis, backwardOctant, verbose)
        const backwardFaceShadows = computeFaceShadows(backwardFaceMaxValues, backwardFaceMinmaxValues, dominantAxis, backwardOctant, errorTolerance, verbose)
        tf.dispose([backwardFaceMinmaxValues, backwardFaceMaxValues])

        const backwardCellShadows = computeCellShadows(backwardFaceShadows, verbose)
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
    })
}

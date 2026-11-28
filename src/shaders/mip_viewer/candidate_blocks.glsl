precision highp float;
precision highp int;

out vec4 fragColor;

#include "./chunks/uniforms/uniforms"
#include "./chunks/functions/getRayOrigin"
#include "./chunks/functions/positionToBlockCoords"
#include "./chunks/functions/blockCoordsToMinPosition"
#include "./chunks/functions/sampleShadow"

void main()
{
    vec3 origin = getRayOrigin(gl_FragCoord.xy);
    // The map group is shared with MIP. Visit its blocks from the camera-facing end.
    vec3 direction = u_ray.reverse ? -u_ray.direction : u_ray.direction;
    vec3 inverse = u_ray.reverse ? -u_ray.inv_direction : u_ray.inv_direction;
    bvec3 parallel = lessThanEqual(abs(direction), vec3(1e-8));
    bvec3 outside = notEqual(clamp(origin, u_box.min_position, u_box.max_position), origin);
    for (int axis = 0; axis < 3; ++axis)
        if (parallel[axis] && outside[axis]) discard;

    const float far = 1e20;
    vec3 low = (u_box.min_position - origin) * inverse;
    vec3 high = (u_box.max_position - origin) * inverse;
    vec3 nearFaces = mix(min(low, high), vec3(-far), parallel);
    vec3 farFaces = mix(max(low, high), vec3(far), parallel);
    float entry = max(max(nearFaces.x, nearFaces.y), nearFaces.z);
    float end = min(min(farFaces.x, farFaces.y), farFaces.z);
    if (end <= entry) discard;

    ivec3 face = ivec3(nearFaces.x == entry ? 1 : 0, nearFaces.y == entry ? 1 : 0, nearFaces.z == entry ? 1 : 0);
    ivec3 last = u_volume.blocked_dimensions - 1;
    ivec3 signs = u_ray.reverse ? -u_ray.sign_direction : u_ray.sign_direction;
    vec3 start = origin + min(entry + 1e-4, (entry + end) * 0.5) * direction;
    ivec3 coords = clamp(positionToBlockCoords(start), ivec3(0), last);
    ivec3 farCorner = (signs + 1) / 2;

    for (int i = 0; i < MAX_BLOCKS; ++i)
    {
        vec3 planes = blockCoordsToMinPosition(coords + farCorner);
        vec3 exits = mix((planes - origin) * inverse, vec3(far), parallel);
        float exit = min(min(exits.x, exits.y), exits.z);
        if (min(exit, end) > entry && !sampleShadow(coords))
        {
            float shade = face.x != 0 ? 0.82 : (face.y != 0 ? 0.99 : 0.68);
            fragColor = vec4(vec3(248.0, 181.0, 100.0) * (shade / 255.0), 1.0);
            return;
        }
        if (exit >= end) break;
        face = ivec3(exits.x == exit ? 1 : 0, exits.y == exit ? 1 : 0, exits.z == exit ? 1 : 0);
        coords += face * signs;
        if (any(lessThan(coords, ivec3(0))) || any(greaterThan(coords, last))) break;
        entry = max(entry, exit);
    }

    discard;
}

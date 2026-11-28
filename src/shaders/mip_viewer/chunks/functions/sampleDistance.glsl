#ifndef SAMPLE_DISTANCE
#define SAMPLE_DISTANCE

// Keep the channel and bit layout in sync with ComputePackedDistanceTexture.ts.
int sampleDistance(in ivec3 coords, out bool empty)
{
    uvec4 u = texelFetch(u_textures.distance_map, coords, 0);

    #if DISTANCE_VARIATION == 0

        uint packed = u.r;
        uint shift = u_ray.group_index;
        uint mask = 0x1u;

    #elif DISTANCE_VARIATION == 1

        const uint MASKS[3] = uint[3](0x1Fu, 0x1Fu, 0x3Fu);

        uint packed = u[u_ray.quadrant_index];
        uint shift = u_ray.dominant_axis * 5u;
        uint mask = MASKS[u_ray.dominant_axis];

    #elif DISTANCE_VARIATION == 2

        uint packed = u[u_ray.dominant_axis];
        uint shift = u_ray.quadrant_index * 8u;
        uint mask = 0xFFu;

    #elif DISTANCE_VARIATION == 3

        const uint MASKS[3]  = uint[3](0x7FFu, 0x7FFu, 0x3FFu);

        uint packed = u[u_ray.quadrant_index];
        uint shift = u_ray.dominant_axis * 11u;
        uint mask = MASKS[u_ray.dominant_axis];

    #endif

    uint d = (packed >> shift) & mask;
    empty = (d != 0u);

    return int(max(d, 1u));
}

#endif

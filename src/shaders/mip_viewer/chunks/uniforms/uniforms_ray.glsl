#ifndef UNIFORMS_RAY
#define UNIFORMS_RAY

struct UniformsRay
{
    vec3  direction;
    vec3  inv_direction;
    ivec3 sign_direction;
    vec3  step_distances;
    float step_distance;
    uint  dominant_axis;
    uint  quadrant_index;
    uint  group_index;
    bool  reverse;
    bool  clip_near;
};

uniform UniformsRay u_ray;

#endif

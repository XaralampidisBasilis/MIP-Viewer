#ifndef SNAP_TRACE_DISTANCE
#define SNAP_TRACE_DISTANCE

float tracePhase(vec2 fragmentPosition)
{
    // Integer hashing keeps the jitter identical across live and capture shader variants.
    uvec2 pixel = uvec2(fragmentPosition);
    uint state = (pixel.x + 65537u * pixel.y) * 747796405u + 2891336453u;
    uint word = ((state >> ((state >> 28u) + 4u)) ^ state) * 277803737u;
    uint bits = (word >> 22u) ^ word;
    return float(bits >> 8u) * (1.0 / 16777216.0);
}

float snapTraceDistanceFloor(float t)
{
    return trace.step_distance * (floor(t / trace.step_distance - ray.phase) + ray.phase);
}

float snapTraceDistanceCeil(float t)
{
    return trace.step_distance * (ceil(t / trace.step_distance - ray.phase) + ray.phase);
}

float snapTraceDistanceFloor(float t, float step_distance, float phase)
{
    return step_distance * (floor(t / step_distance - phase) + phase);
}

float snapTraceDistanceCeil(float t, float step_distance, float phase)
{
    return step_distance * (ceil(t / step_distance - phase) + phase);
}

#endif

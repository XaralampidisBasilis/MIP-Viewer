precision highp float;
precision highp int;

out vec4 fragColor;
uniform vec2 u_capture_pixel;

#include "./chunks/utils/utils"
#include "./chunks/uniforms/uniforms"
#include "./chunks/structs/structs"
#include "./chunks/functions/functions"
#include "./chunks/capture_events"

void main()
{
    capture_column = int(gl_FragCoord.x);
    capture_row = int(gl_FragCoord.y);

    #include "./chunks/structs/set_structs"
    #include "./chunks/raycast/compute_raycast"

    if (ray.span_distance <= 0.0)
    {
        fragColor = capture_column == 0 && capture_row == 0 ? vec4(ray.origin, -1.0) : vec4(0.0);
        if (capture_column == 3 && capture_row == 0) fragColor.a = 2.0;
        return;
    }

    #include "./chunks/march/compute_march"

    // The first four columns contain ray metadata. Remaining columns contain traversal visits.
    if (capture_row == 0)
    {
        if (capture_column == 0) fragColor = vec4(ray.origin, 1.0);
        else if (capture_column == 1) fragColor = vec4(ray.start_distance, ray.end_distance,
            u_ray.reverse ? volume_interval.y : volume_interval.x, ray.phase);
        else if (capture_column == 2) fragColor = vec4(mip.value, float(capture_has_winner),
            float(capture_tied), float(capture_count));
        else if (capture_column == 3) fragColor = vec4(float(stats.num_volume_fetches),
            float(stats.num_distance_fetches), float(stats.num_mips), 2.0);
        else fragColor = capture_event;
    }
    else
    {
        if (capture_column == 0) fragColor = vec4(u_ray.direction, float(u_ray.reverse));
        else if (capture_column == 1) fragColor = vec4(mip.position, mip.distance);
        else if (capture_column == 2) fragColor = vec4(float(stats.num_cells), float(capture_traces),
            float(stats.num_blocks), float(capture_skips));
        else if (capture_column == 3) fragColor = vec4(0.0);
        else fragColor = capture_event;
    }
}


// Compose colors
float intensity = mip.value;
if (u_shading.window_low != 0.0 || u_shading.window_high != 1.0)
{
    intensity = clamp((mip.value - u_shading.window_low) / (u_shading.window_high - u_shading.window_low), 0.0, 1.0);
}
frag.color = colormap(u_shading.colormap, intensity);

// float depth = map(u_box.min_distance, u_box.max_distance, mip.distance);
// if (u_ray.reverse) depth = 1.0 - depth;
// frag.color = mix(frag.color, vec3(1.0 - depth), u_debug.variable1);

fragColor = vec4(frag.color, 1.0);
#ifdef STRUCT_RAY

#ifdef RAY_CAPTURE
vec2 ray_pixel     = u_capture_pixel;
#else
vec2 ray_pixel     = gl_FragCoord.xy;
#endif
ray.origin         = getRayOrigin(ray_pixel);
ray.phase          = tracePhase(ray_pixel);
ray.discarded      = false;
ray.eps_direction  = u_ray.direction * 0.001;
ray.eps_distance   = u_ray.step_distance * 0.001;
ray.start_position = vec3(0.0);
ray.end_position   = vec3(0.0);
ray.start_distance = 0.0;
ray.end_distance   = 0.0;
ray.span_distance  = 0.0;

#endif // STRUCT_RAY

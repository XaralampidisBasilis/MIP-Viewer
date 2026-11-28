
// compute current ray intersection distances with the volume box
vec2 ray_start_end_distance = intersect_box(u_box.min_position, u_box.max_position, ray.origin, u_ray.inv_direction);
#ifdef RAY_CAPTURE
// Depth is measured from the physical volume entry, including when the near plane clips the ray.
vec2 volume_interval = ray_start_end_distance;
#endif
if (u_ray.clip_near)
{
    // The unprojected origin lies on the near plane. The march may run in reverse.
    if (u_ray.reverse) ray_start_end_distance.y = min(ray_start_end_distance.y, 0.0);
    else ray_start_end_distance.x = max(ray_start_end_distance.x, 0.0);
}

// update ray distances
ray.start_distance = ray_start_end_distance.x;
ray.end_distance   = ray_start_end_distance.y;

ray.span_distance  = ray.end_distance - ray.start_distance;
ray.start_position = distanceToPosition(ray.start_distance); 
ray.end_position   = distanceToPosition(ray.end_distance);

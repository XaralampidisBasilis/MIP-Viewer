
// The one-block format stores a shadow flag. Other formats store skip radii.
#if DISTANCE_VARIATION == 0
#include "./update_block_in_ray/skipping_method_0"

#else
#include "./update_block_in_ray/skipping_method_1"
#endif

#ifdef RAY_CAPTURE
captureBlock(block.empty, block.coords, block.entry_distance, block.exit_distance, block.step_radius);
#endif


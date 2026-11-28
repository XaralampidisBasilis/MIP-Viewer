
// Increment distance
trace.distance += trace.step_distance;

// Compute position
trace.position = distanceToPosition(trace.distance); 

// Compute termination condition
trace.terminated = trace.distance > block.exit_distance; 


// Update value
trace.value = sampleVolume(trace.position);

#ifdef RAY_CAPTURE
captureTrace(trace.distance, trace.value);
#endif

// update stats
#if DEBUG_ENABLED == 1

    stats.num_volume_fetches += 1;
    stats.num_traces += 1;

#endif

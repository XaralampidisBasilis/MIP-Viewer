

// UPDATE_MIP_IN_CUBIC
mip.update = shouldUpdateMip(mip.value, cubic.max_value);

if (mip.update) 
{
    mip.distance = mix(cell.entry_distance, cell.exit_distance, cubic.argmax_point);
    mip.value = cubic.max_value;

    #if DEBUG_ENABLED == 1

        stats.num_mips += 1;

    #endif
}

#ifdef RAY_CAPTURE
if (mip.update) capturePeak(mip.distance, mip.value, true);
captureTie(cell.entry_distance, cubic.values.x);
captureTie(cell.exit_distance, cubic.values.w);
#if BERNSTEIN_ENABLED == 1
if (cubic.maximize)
#endif
    captureTie(mix(cell.entry_distance, cell.exit_distance, cubic.argmax_point), cubic.max_value);
#endif

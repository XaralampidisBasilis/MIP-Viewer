
// START_MIP_IN_CUBIC
mip.update = shouldUpdateMip(mip.value, cubic.values.w);

if (mip.update)
{
    mip.distance = ray.start_distance;
    mip.value = cubic.values.w;

    #if DEBUG_ENABLED == 1

        stats.num_mips += 1;

    #endif

}

#ifdef RAY_CAPTURE
capturePeak(ray.start_distance, cubic.values.w, mip.update);
#endif

#ifndef SAMPLE_SHADOW
#define SAMPLE_SHADOW

#ifndef SAMPLE_DISTANCE
#include "./sampleDistance"
#endif

bool sampleShadow(in ivec3 coords)
{
    bool shadowed;
    sampleDistance(coords, shadowed);
    return shadowed;
}

#endif

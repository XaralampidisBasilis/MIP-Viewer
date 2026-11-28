#ifndef UNIFORMS_SHADING
#define UNIFORMS_SHADING

struct UniformsShading
{
    int colormap;
    float window_low;
    float window_high;
};

uniform UniformsShading u_shading;

#endif 

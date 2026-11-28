precision highp float;
precision highp int;

out vec4 fragColor;
uniform vec3 u_profile_start;
uniform vec3 u_profile_end;
uniform float u_profile_steps;

#include "./chunks/uniforms/uniforms_volume"
#include "./chunks/uniforms/uniforms_textures"
#include "./chunks/functions/sampleVolume"

void main()
{
    float t = (gl_FragCoord.x - 0.5) / u_profile_steps;
    float value = sampleVolume(mix(u_profile_start, u_profile_end, t));
    fragColor = vec4(value, 0.0, 0.0, 1.0);
}

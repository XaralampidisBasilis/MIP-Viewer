// Each fragment marches the same frozen ray and retains the block visit for its column.
int capture_column, capture_row;
int capture_count = 0, capture_traces = 0, capture_skips = 0;
vec4 capture_event = vec4(0.0);
bool capture_has_winner = false, capture_tied = false;

void captureBlock(bool shadowed, ivec3 coords, float entry, float exit, int radius)
{
    capture_skips += int(shadowed);
    if (capture_count + 4 == capture_column)
        capture_event = capture_row == 0 ? vec4(shadowed ? 1.0 : 2.0, entry, exit, float(radius)) : vec4(vec3(coords), 0.0);
    capture_count++;
}

void captureTrace()
{
    capture_traces++;
}

void captureTie(float distance, float value)
{
    if (capture_has_winner && value == mip.value && abs(distance - mip.distance) > 1e-4)
        capture_tied = true;
}

void capturePeak(float distance, float value, bool replaced)
{
    if (replaced)
    {
        capture_has_winner = true;
        capture_tied = false;
    }
    else captureTie(distance, value);
}

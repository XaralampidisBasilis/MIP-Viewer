// Each fragment marches the same frozen ray and retains the event for its column.
int capture_column, capture_row;
int capture_count = 0, capture_traces = 0, capture_skips = 0;
vec4 capture_event = vec4(0.0);
bool capture_has_winner = false, capture_tied = false;

void captureVisit(vec4 interval, vec4 detail)
{
    if (capture_count + 4 == capture_column)
        capture_event = capture_row == 0 ? interval : detail;
    capture_count++;
}

void captureBlock(bool shadowed, ivec3 coords, float entry, float exit, int radius)
{
    capture_skips += int(shadowed);
    captureVisit(vec4(shadowed ? 1.0 : 2.0, entry, exit, float(radius)), vec4(vec3(coords), 0.0));
}

void captureCell(float entry, float exit)
{
    captureVisit(vec4(3.0, entry, exit, 0.0), vec4(0.0));
}

void captureTrace(float distance, float value)
{
    capture_traces++;
    captureVisit(vec4(4.0, distance, distance, value), vec4(0.0));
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

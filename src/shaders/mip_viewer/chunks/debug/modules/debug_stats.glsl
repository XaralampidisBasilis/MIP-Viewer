
// COMPUTE DEBUG

#define COUNTER_COLOR(count, reference) to_color(turboBurn(float(count) / (u_debug.counter_maximum > 0.0 ? u_debug.counter_maximum : float(reference))))

// num cells
vec4 debug_stats_num_cells = COUNTER_COLOR(stats.num_cells, MAX_CELLS);

// num traces
vec4 debug_stats_num_traces = COUNTER_COLOR(stats.num_traces, MAX_TRACES);

// num mips
vec4 debug_stats_num_mips = COUNTER_COLOR(stats.num_mips, MAX_CELLS);

// num cubics
vec4 debug_stats_num_maxima = COUNTER_COLOR(stats.num_maxima, MAX_CELLS);

// num blocks
vec4 debug_stats_num_blocks = COUNTER_COLOR(stats.num_blocks, MAX_BLOCKS);

// num fetches
vec4 debug_stats_num_fetches = COUNTER_COLOR(stats.num_volume_fetches + stats.num_distance_fetches, MAX_CELLS + MAX_BLOCKS);

// num_volume_fetches
vec4 debug_stats_num_volume_fetches = COUNTER_COLOR(stats.num_volume_fetches, MAX_CELLS);

// num_distance_fetches
vec4 debug_stats_num_distance_fetches = COUNTER_COLOR(stats.num_distance_fetches, MAX_BLOCKS);


// PRINT DEBUG
switch (u_debug.option - 900)
{
    case 1: fragColor = debug_stats_num_cells;             break;
    case 2: fragColor = debug_stats_num_traces;            break;
    case 3: fragColor = debug_stats_num_mips;              break;
    case 4: fragColor = debug_stats_num_maxima;            break;
    case 5: fragColor = debug_stats_num_blocks;            break;
    case 7: fragColor = debug_stats_num_fetches;           break;
    case 8: fragColor = debug_stats_num_volume_fetches;    break;
    case 9: fragColor = debug_stats_num_distance_fetches;  break;
}

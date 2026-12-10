// POGEMA native dynamics, based on Cognitive-AI-Systems/pogema 91bbceea.
// Copyright (c) 2022, Alexey Skrynnik. MIT license: see LICENSE alongside this file.
#include <assert.h>
#include <stdlib.h>
#include <string.h>
typedef float obs_t;
#include "pufferenv.h"
#include "rlgl.h"

#ifndef POGEMA_RADIUS
#define POGEMA_RADIUS 5
#endif
#ifndef POGEMA_OBSERVATION
#define POGEMA_OBSERVATION 0
#endif
#ifndef POGEMA_MAP_WIDTH
#define POGEMA_MAP_WIDTH 32
#endif
#ifndef POGEMA_MAP_HEIGHT
#define POGEMA_MAP_HEIGHT 32
#endif
#define POGEMA_VIEW (2 * POGEMA_RADIUS + 1)
#define POGEMA_PLANE (POGEMA_VIEW * POGEMA_VIEW)
#define POGEMA_XY (2 * POGEMA_PLANE)
#define POGEMA_TARGET_XY (POGEMA_XY + 2)
#define POGEMA_GLOBAL_MAP (POGEMA_XY + 4)
#define POGEMA_GLOBAL_CELLS \
    ((POGEMA_MAP_WIDTH + 2 * POGEMA_RADIUS) * (POGEMA_MAP_HEIGHT + 2 * POGEMA_RADIUS))
#define POGEMA_GLOBAL_XY (POGEMA_GLOBAL_MAP + POGEMA_GLOBAL_CELLS)
#define POGEMA_GLOBAL_TARGET_XY (POGEMA_GLOBAL_XY + 2)
#define OBS_SIZE (POGEMA_OBSERVATION == 0 ? 3 * POGEMA_PLANE : \
    (POGEMA_OBSERVATION == 1 ? POGEMA_XY + 4 : POGEMA_GLOBAL_TARGET_XY + 2))
#define ACT_SIZES {5}
#define NUM_ATNS 1
#define MY_VEC_INIT
#ifndef POGEMA_DEFAULT_SPS
#define POGEMA_DEFAULT_SPS 60
#endif
#define PUF_STEPS_PER_SEC (env.render_sps ? env.render_sps : POGEMA_DEFAULT_SPS)
#ifdef POGEMA_WEB_SPEED_SLIDER
int pogema_web_speed(void);
#endif
#ifndef POGEMA_MAX_AGENTS
#define POGEMA_MAX_AGENTS 1024
#endif
#define POGEMA_THROUGHPUT_WINDOW 32
#define POGEMA_PROGRESS_FAMILIES 6

struct Log {
    float perf;
    float score;
    float episode_length;
    float throughput;
    float ISR;
    float CSR;
    float throughput_p10_32;
    float SoC;
    float makespan;
    float topology_episodes[POGEMA_PROGRESS_FAMILIES + 1];
    float topology_arrivals[POGEMA_PROGRESS_FAMILIES + 1];
    float n;
};

struct Env {
    Log log;
    Agent agents[POGEMA_MAX_AGENTS];
    int tag;
    int boundary_reached;
    int num_agents;
    unsigned int rng;
    int size;
    int width;
    int height;
    int stride;
    int rows;
    int cells;
    int max_episode_steps;
    int collision_system; // 0 priority, 1 block_both, 2 soft
    int on_target; // 0 finish, 1 nothing, 2 restart
    int empty_outside;
    double density;
    int map_generator; // 0 random obstacles, 1 maze, 2 warehouse
    int maze_corridor_width;
    double maze_loop_fraction;
    float blocked_move_cost;
    float local_route_reward;
    float passing_reward;
    float passing_discount;
    int* passing_distances;
    int progress_mode; // 0 off, 1 fixed open traffic, 2 adaptive mazes
    int progress_family;
    int progress_resets;
    unsigned progress_rng;
    float progress_explore;
    float progress_loop_min, progress_loop_max;
    float progress_fast[POGEMA_PROGRESS_FAMILIES];
    float progress_slow[POGEMA_PROGRESS_FAMILIES];
    int progress_seen[POGEMA_PROGRESS_FAMILIES];
    int tick;
    int completed;
    int deliveries;
    int delivery_history[POGEMA_THROUGHPUT_WINDOW];
    int rolling_deliveries;
    int* throughput_samples;
    int selected;
    int rendering;
    int render_sps;
    signed char* rover_heading;
    int has_map;
    int fixed_starts;
    int has_goal_sequences;
    int num_possible_starts;
    int num_possible_goals;
    int* memory;
    int* obstacles;
    int* occupancy;
    int* component;
    int* points;
    int* offsets;
    int* queue;
    int* counts;
    int* head;
    int* tail;
    int* base_map;
    int* goals;
    int* possible_starts;
    int* possible_goals;
    float* final_observations;
    int goal_begin[POGEMA_MAX_AGENTS + 1];
    int goal_index[POGEMA_MAX_AGENTS];
    int fixed_start[POGEMA_MAX_AGENTS];
    int start[POGEMA_MAX_AGENTS];
    int intended[POGEMA_MAX_AGENTS];
    int pos[POGEMA_MAX_AGENTS];
    int goal[POGEMA_MAX_AGENTS];
    int dest[POGEMA_MAX_AGENTS];
    int next[POGEMA_MAX_AGENTS];
    int prev[POGEMA_MAX_AGENTS];
    int active[POGEMA_MAX_AGENTS];
    int last_active[POGEMA_MAX_AGENTS];
    int was_on_goal[POGEMA_MAX_AGENTS];
    int terminated[POGEMA_MAX_AGENTS];
    int truncated[POGEMA_MAX_AGENTS];
    int solve_time[POGEMA_MAX_AGENTS];
};

void pogema_observe(Env* env) {
    int r = POGEMA_RADIUS;
    for (int i = 0; i < env->num_agents; i++) {
        float* obs = env->agents[i].observations;
        int p = env->pos[i];
        int top = p - r * env->stride - r;
        for (int y = 0; y < POGEMA_VIEW; y++) {
            for (int x = 0; x < POGEMA_VIEW; x++) {
                int k = y * POGEMA_VIEW + x;
                int cell = top + y * env->stride + x;
                int tile = env->obstacles[cell];
                obs[k] = tile == 1;
                obs[POGEMA_PLANE + k] = tile == 2 || env->occupancy[cell] >= 0;
            }
        }
        if (POGEMA_OBSERVATION == 0) {
            memset(obs + 2 * POGEMA_PLANE, 0, POGEMA_PLANE * sizeof(float));
            int dy = env->goal[i] / env->stride - p / env->stride;
            int dx = env->goal[i] % env->stride - p % env->stride;
            dy = dy < -r ? -r : (dy > r ? r : dy);
            dx = dx < -r ? -r : (dx > r ? r : dx);
            obs[2 * POGEMA_PLANE + (dy + r) * POGEMA_VIEW + dx + r] = 1;
        } else {
            int origin = env->start[i];
            obs[POGEMA_XY] = p / env->stride - origin / env->stride;
            obs[POGEMA_XY + 1] = p % env->stride - origin % env->stride;
            obs[POGEMA_TARGET_XY] = env->goal[i] / env->stride - origin / env->stride;
            obs[POGEMA_TARGET_XY + 1] = env->goal[i] % env->stride - origin % env->stride;
            if (POGEMA_OBSERVATION == 2) {
                obs[POGEMA_GLOBAL_XY] = p / env->stride;
                obs[POGEMA_GLOBAL_XY + 1] = p % env->stride;
                obs[POGEMA_GLOBAL_TARGET_XY] = env->goal[i] / env->stride;
                obs[POGEMA_GLOBAL_TARGET_XY + 1] = env->goal[i] % env->stride;
            }
        }
    }
}

void pogema_components(Env* env) {
    memset(env->component, -1, env->cells * sizeof(int));
    int components = 0;
    int moves[4] = {-env->stride, env->stride, -1, 1};
    for (int p = 0; p < env->cells; p++) {
        if (env->obstacles[p] || env->component[p] >= 0) {
            continue;
        }
        int read = 0;
        int end = 1;
        env->queue[0] = p;
        env->component[p] = components;
        while (read < end) {
            int cell = env->queue[read++];
            for (int d = 0; d < 4; d++) {
                int q = cell + moves[d];
                if (q < 0 || q >= env->cells ||
                    (d >= 2 && q / env->stride != cell / env->stride)) {
                    continue;
                }
                if (!env->obstacles[q] && env->component[q] < 0) {
                    env->component[q] = components;
                    env->queue[end++] = q;
                }
            }
        }
        env->counts[components++] = end;
    }
    env->offsets[0] = 0;
    for (int c = 0; c < components; c++) {
        env->offsets[c + 1] = env->offsets[c] + env->counts[c];
        env->queue[c] = env->offsets[c];
    }
    // Upstream samples lifelong component cells in row-major, not BFS order.
    for (int p = 0; p < env->cells; p++) {
        if (env->component[p] >= 0) {
            env->points[env->queue[env->component[p]]++] = p;
        }
    }
}

void pogema_shuffle(Env* env, int* points, int count) {
    for (int j = count - 1; j > 0; j--) {
        int k = rand_r(&env->rng) % (j + 1);
        int tmp = points[j];
        points[j] = points[k];
        points[k] = tmp;
    }
}

static int pogema_warehouse_side(int width) {
    return width / 8;
}

static int pogema_warehouse_sections(int storage_width) {
    int sections = (storage_width + 5) / 11;
    return sections > 2 ? sections : 2;
}

static int pogema_warehouse_face(Env* env, int p, int y) {
    return (y > 0 && env->obstacles[p - env->stride]) ||
        (y + 1 < env->height && env->obstacles[p + env->stride]);
}

void puf_reset(Env* env) {
    if (env->progress_mode == 2) {
        int family;
        if (env->progress_resets < POGEMA_PROGRESS_FAMILIES) {
            family = (env->progress_resets + env->progress_rng) % POGEMA_PROGRESS_FAMILIES;
        } else {
            double pick = rand_r(&env->progress_rng) / ((double)RAND_MAX + 1);
            float weights[POGEMA_PROGRESS_FAMILIES];
            float sum = 0;
            for (int i = 0; i < POGEMA_PROGRESS_FAMILIES; i++) {
                weights[i] = fmaxf(0, env->progress_fast[i] - env->progress_slow[i]);
                sum += weights[i];
            }
            if (!sum || pick < env->progress_explore) {
                family = rand_r(&env->progress_rng) % POGEMA_PROGRESS_FAMILIES;
            } else {
                pick = sum * (pick - env->progress_explore) / (1 - env->progress_explore);
                family = 0;
                while (family < POGEMA_PROGRESS_FAMILIES - 1 && pick >= weights[family]) {
                    pick -= weights[family++];
                }
            }
        }
        if (env->progress_resets < POGEMA_PROGRESS_FAMILIES) {
            env->progress_resets++;
        }
        env->progress_family = family;
        env->maze_corridor_width = 1 + family / 2;
        double u = rand_r(&env->rng) / ((double)RAND_MAX + 1);
        env->maze_loop_fraction = env->progress_loop_min +
            (env->progress_loop_max - env->progress_loop_min) * ((family % 2 + u) * 0.5);
    }
    int r = POGEMA_RADIUS;
    int s = env->stride;
    int placed = 0;
    int assigned = 0;
    for (int attempt = 0; attempt < 11; attempt++) {
        for (int p = 0; p < env->cells; p++) {
            int y = p / s;
            int x = p % s;
            int inside = y >= r && y < r + env->height &&
                x >= r && x < r + env->width;
            int wall = ((y == r - 1 || y == r + env->height) &&
                x >= r - 1 && x <= r + env->width) ||
                ((x == r - 1 || x == r + env->width) &&
                y >= r - 1 && y <= r + env->height);
            env->obstacles[p] = inside && env->has_map ? env->base_map[p] :
                (inside && env->map_generator ? 1 :
                ((!env->empty_outside || inside) &&
                rand_r(&env->rng) / ((double)RAND_MAX + 1) < env->density));
            if (wall) {
                env->obstacles[p] = 1;
            }
            env->occupancy[p] = -1;
        }
        if (env->map_generator == 1) {
            int w = env->maze_corridor_width;
            int pitch = w + 1;
            int cols = (env->width - 1) / pitch;
            int rows = (env->height - 1) / pitch;
            int nodes = cols * rows;
            memset(env->component, 0, nodes * sizeof(int));
            memset(env->head, 0, nodes * sizeof(int));
            int root = rand_r(&env->rng) % nodes;
            env->queue[0] = root;
            env->component[root] = 1;
            int depth = 1;
            int dx[4] = {-1, 1, 0, 0};
            int dy[4] = {0, 0, -1, 1};
            // Iterative DFS: a connected tree with long, winding corridors.
            while (depth) {
                int p = env->queue[depth - 1];
                int x = p % cols;
                int y = p / cols;
                int directions[4];
                int count = 0;
                for (int d = 0; d < 4; d++) {
                    int xx = x + dx[d];
                    int yy = y + dy[d];
                    if (xx >= 0 && xx < cols && yy >= 0 && yy < rows &&
                        !env->component[yy * cols + xx]) {
                        directions[count++] = d;
                    }
                }
                if (!count) {
                    depth--;
                    continue;
                }
                int d = directions[rand_r(&env->rng) % count];
                int q = p + dy[d] * cols + dx[d];
                env->head[p] |= 1 << d;
                env->head[q] |= 1 << (d ^ 1);
                env->component[q] = 1;
                env->queue[depth++] = q;
            }
            // Sample missing edges without replacement: exact coarse cycle count.
            int missing = 0;
            for (int p = 0; p < nodes; p++) {
                if (p % cols + 1 < cols && !(env->head[p] & 2)) {
                    env->points[missing++] = 2 * p;
                }
                if (p / cols + 1 < rows && !(env->head[p] & 8)) {
                    env->points[missing++] = 2 * p + 1;
                }
            }
            int extra = env->maze_loop_fraction * missing + 0.5;
            for (int j = 0; j < extra; j++) {
                int k = j + rand_r(&env->rng) % (missing - j);
                int edge = env->points[k];
                env->points[k] = env->points[j];
                int p = edge / 2;
                int d = edge % 2 ? 3 : 1;
                int q = p + dy[d] * cols + dx[d];
                env->head[p] |= 1 << d;
                env->head[q] |= 1 << (d ^ 1);
            }
            // Junction blocks and passages have the same configurable width.
            for (int p = 0; p < nodes; p++) {
                int base = (r + 1 + p / cols * pitch) * s +
                    r + 1 + p % cols * pitch;
                for (int y = 0; y < w; y++) {
                    memset(env->obstacles + base + y * s, 0, w * sizeof(int));
                    if (env->head[p] & 2) {
                        env->obstacles[base + y * s + w] = 0;
                    }
                    if (env->head[p] & 8) {
                        env->obstacles[base + w * s + y] = 0;
                    }
                }
            }
        }
        if (env->map_generator == 2) {
            int width = env->width;
            int side = pogema_warehouse_side(width);
            int storage = width - 2 * side;
            int sections = pogema_warehouse_sections(storage);
            env->num_possible_starts = 0;
            env->num_possible_goals = 0;
            for (int y = 0; y < env->height; y++) {
                int base = (y + r) * s + r;
                memset(env->obstacles + base, 0, width * sizeof(int));
                for (int x = 0; x < side; x++) {
                    env->possible_starts[env->num_possible_starts++] = base + x;
                    env->possible_starts[env->num_possible_starts++] = base + width - 1 - x;
                }
            }
            for (int y = 2; y + 1 < env->height; y += 4) {
                int base = (y + r) * s + r + side;
                int* row = env->obstacles + base;
                for (int x = 0; x < storage; x++) {
                    row[x] = 1;
                }
                // Leave at least one internal crossing; the outer lanes always bypass the racks.
                int omit = sections > 2 && rand_r(&env->rng) % 4 == 0 ?
                    1 + rand_r(&env->rng) % (sections - 1) : 0;
                for (int i = 1; i < sections; i++) {
                    if (i != omit) {
                        row[(int)((int64_t)i * storage / sections) + rand_r(&env->rng) % 5 - 2] = 0;
                    }
                }
                for (int x = 0; x < storage; x++) {
                    if (row[x]) {
                        env->possible_goals[env->num_possible_goals++] = base + x - s;
                        env->possible_goals[env->num_possible_goals++] = base + x + s;
                    }
                }
            }
        }
        if (env->fixed_starts) {
            for (int i = 0; i < env->num_agents; i++) {
                env->pos[i] = env->fixed_start[i];
                env->goal[i] = env->goals[env->goal_begin[i]];
                env->obstacles[env->pos[i]] = 0;
                env->obstacles[env->goal[i]] = 0;
            }
            if (!env->passing_distances) {
                pogema_components(env);
            }
            break;
        }
        pogema_components(env);
        if (env->num_possible_starts && env->num_possible_goals) {
            // Pools stay mutable: upstream shuffles the configured lists in place.
            pogema_shuffle(env, env->possible_starts, env->num_possible_starts);
            pogema_shuffle(env, env->possible_goals, env->num_possible_goals);
            for (int i = 0; i < env->num_agents; i++) {
                env->pos[i] = env->possible_starts[i];
                env->goal[i] = env->possible_goals[i];
            }
            break;
        }
        int free_cells = 0;
        for (int y = r; y < r + env->height; y++) {
            for (int x = r; x < r + env->width; x++) {
                int p = y * s + x;
                if (!env->obstacles[p]) {
                    env->queue[free_cells++] = p;
                    env->head[env->component[p]] = -1;
                    env->counts[env->component[p]] =
                        env->offsets[env->component[p] + 1] -
                        env->offsets[env->component[p]];
                }
            }
        }
        pogema_shuffle(env, env->queue, free_cells);
        placed = 0;
        assigned = 0;
        for (int j = 0; j < free_cells && assigned < env->num_agents; j++) {
            int p = env->queue[j];
            int c = env->component[p];
            int pending = env->head[c];
            if (pending >= 0) {
                env->goal[pending] = p;
                env->head[c] = -1;
                assigned++;
            } else if (placed < env->num_agents && env->counts[c] >= 2) {
                int i = placed++;
                env->counts[c] -= 2;
                env->head[c] = i;
                env->pos[i] = p;
            }
        }
        if (assigned == env->num_agents) {
            break;
        }
        assert(attempt < 10 && "Not enough free cells: reduce density or agent count");
    }
    for (int i = 0; i < env->num_agents; i++) {
        env->active[i] = 1;
        env->start[i] = env->pos[i];
        env->goal_index[i] = 0;
        env->solve_time[i] = -1;
        env->was_on_goal[i] = env->pos[i] == env->goal[i];
        assert(env->occupancy[env->pos[i]] == -1 && "Overlapping starts in task");
        env->occupancy[env->pos[i]] = i;
        if (POGEMA_OBSERVATION == 2) {
            for (int p = 0; p < env->cells; p++) {
                env->agents[i].observations[POGEMA_GLOBAL_MAP + p] = env->obstacles[p];
            }
        }
    }
    env->tick = 0;
    if (env->rover_heading) {
        memset(env->rover_heading, 0, env->num_agents * sizeof(*env->rover_heading));
    }
    env->completed = 0;
    env->deliveries = 0;
    env->rolling_deliveries = 0;
    env->boundary_reached = 0;
    pogema_observe(env);
}

int pogema_compare_delivery_counts(const void* a, const void* b) {
    return *(const int*)a - *(const int*)b;
}

int pogema_local_distance(Env* env, int p, int goal) {
    int s = env->stride;
    int y = goal / s - p / s;
    int x = goal % s - p % s;
    int distance = abs(y) + abs(x);
    if (!distance || (x && y)) {
        return distance;
    }
    int forward = x ? (x > 0 ? 1 : -1) : (y > 0 ? s : -s);
    int side = x ? s : 1;
    int q = p + forward;
    if (env->occupancy[q] < 0 && env->obstacles[q] != 2) {
        return distance;
    }
    int beyond = q + forward;
    if (env->obstacles[beyond] || env->occupancy[beyond] >= 0) {
        return distance;
    }
    for (int d = -side; d <= side; d += 2 * side) {
        int a = p + d, b = q + d, c = beyond + d;
        if (!(env->obstacles[a] || env->obstacles[b] || env->obstacles[c]) &&
                env->occupancy[a] < 0 && env->occupancy[b] < 0 && env->occupancy[c] < 0) {
            return distance + 2;
        }
    }
    return distance;
}

// Raw transition for consumers that need the final state before Ocean autoreset.
void pogema_step(Env* env) {
    int s = env->stride;
    int moves[5] = {0, -s, s, -1, 1};
    env->boundary_reached = 0;
    for (int i = 0; i < env->num_agents; i++) {
        env->agents[i].rewards[0] = 0;
        env->agents[i].terminals[0] = !env->active[i];
        int action = env->agents[i].actions[0];
        assert(action >= 0 && action < 5);
        env->dest[i] = env->pos[i] + moves[action];
        env->intended[i] = env->dest[i];
        if (env->blocked_move_cost && env->active[i] && action &&
                env->occupancy[env->intended[i]] >= 0) {
            env->agents[i].rewards[0] = -env->blocked_move_cost;
        }
        if (env->local_route_reward && env->active[i] && action) {
            env->agents[i].rewards[0] = env->local_route_reward *
                pogema_local_distance(env, env->pos[i], env->goal[i]);
        }
        if (env->passing_reward && env->active[i]) {
            int* distance = env->passing_distances + env->goal_index[i] * env->cells;
            env->agents[i].rewards[0] = env->passing_reward * distance[env->pos[i]];
        }
    }
    if (env->collision_system == 0) {
        for (int i = 0; i < env->num_agents; i++) {
            int q = env->dest[i];
            if (env->active[i] && !env->obstacles[q] && env->occupancy[q] < 0) {
                env->occupancy[env->pos[i]] = -1;
                env->occupancy[q] = i;
                if (env->rover_heading && q != env->pos[i]) {
                    int delta = q - env->pos[i];
                    env->rover_heading[i] = delta == 1 ? 1 : delta == -1 ? -1 : delta > 0 ? 2 : 0;
                }
                env->pos[i] = q;
            }
        }
    } else {
        for (int i = 0; i < env->num_agents; i++) {
            env->counts[env->pos[i]] = 0;
            env->counts[env->dest[i]] = 0;
            env->head[env->pos[i]] = -1;
            env->head[env->dest[i]] = -1;
        }
        for (int i = 0; i < env->num_agents; i++) {
            if (!env->active[i]) {
                continue;
            }
            int q = env->dest[i];
            env->prev[i] = env->counts[q] ? env->tail[q] : -1;
            env->next[i] = -1;
            if (env->counts[q]) {
                env->next[env->tail[q]] = i;
            } else {
                env->head[q] = i;
            }
            env->tail[q] = i;
            env->counts[q]++;
        }
        if (env->collision_system == 1) {
            for (int i = 0; i < env->num_agents; i++) {
                int q = env->dest[i];
                if (env->obstacles[q] || env->occupancy[q] >= 0 || env->counts[q] > 1) {
                    env->dest[i] = env->pos[i];
                }
            }
        } else {
            // Cancel swaps first, then vertex/obstacle conflicts in reverse agent order.
            for (int pass = 0; pass < 2; pass++) {
                for (int j = 0; j < env->num_agents; j++) {
                    int i = pass ? env->num_agents - 1 - j : j;
                    if (!env->active[i]) {
                        continue;
                    }
                    int q = env->dest[i];
                    int occupant = env->occupancy[q];
                    int conflict = pass ? env->counts[q] > 1 || env->obstacles[q] :
                        q != env->pos[i] && occupant >= 0 &&
                        env->intended[occupant] == env->pos[i];
                    if (!conflict) {
                        continue;
                    }
                    // A cancelled move may displace a mover targeting its original cell.
                    do {
                        q = env->dest[i];
                        int before = env->prev[i];
                        int after = env->next[i];
                        if (before >= 0) {
                            env->next[before] = after;
                        } else {
                            env->head[q] = after;
                        }
                        if (after >= 0) {
                            env->prev[after] = before;
                        } else {
                            env->tail[q] = before;
                        }
                        env->counts[q]--;
                        int p = env->pos[i];
                        int displaced = env->head[p];
                        env->prev[i] = env->counts[p] ? env->tail[p] : -1;
                        env->next[i] = -1;
                        if (env->counts[p]) {
                            env->next[env->tail[p]] = i;
                        } else {
                            env->head[p] = i;
                        }
                        env->tail[p] = i;
                        env->counts[p]++;
                        env->dest[i] = p;
                        i = pass ? displaced : -1;
                    } while (i >= 0);
                }
            }
        }
        for (int i = 0; i < env->num_agents; i++) {
            if (env->active[i]) {
                env->occupancy[env->pos[i]] = -1;
            }
        }
        for (int i = 0; i < env->num_agents; i++) {
            if (env->active[i]) {
                if (env->rover_heading && env->dest[i] != env->pos[i]) {
                    int delta = env->dest[i] - env->pos[i];
                    env->rover_heading[i] = delta == 1 ? 1 : delta == -1 ? -1 : delta > 0 ? 2 : 0;
                }
                env->pos[i] = env->dest[i];
                env->occupancy[env->pos[i]] = i;
            }
        }
    }
    int on_goals = 0;
    for (int i = 0; i < env->num_agents; i++) {
        env->was_on_goal[i] = env->active[i] && env->pos[i] == env->goal[i];
        if (env->blocked_move_cost && env->pos[i] == env->intended[i]) {
            env->agents[i].rewards[0] = 0;
        }
        if (env->local_route_reward && env->active[i] && env->agents[i].actions[0]) {
            float* reward = env->agents[i].rewards;
            if (env->pos[i] == env->intended[i]) {
                *reward -= env->local_route_reward *
                    pogema_local_distance(env, env->pos[i], env->goal[i]);
            } else {
                *reward = 0;
            }
        }
        if (env->passing_reward && env->active[i] &&
                env->tick + 1 < env->max_episode_steps) {
            int* distance = env->passing_distances + env->goal_index[i] * env->cells;
            env->agents[i].rewards[0] -=
                env->passing_reward * env->passing_discount * distance[env->pos[i]];
        }
    }
    for (int i = 0; i < env->num_agents; i++) {
        if (!env->was_on_goal[i]) {
            continue;
        }
        on_goals++;
        if (env->on_target == 1) {
            continue;
        }
        env->agents[i].rewards[0] += 1;
        env->deliveries++;
        if (env->on_target == 0) {
            env->active[i] = 0;
            env->occupancy[env->pos[i]] = -1;
            env->agents[i].terminals[0] = 1;
            env->completed++;
        } else {
            if (env->has_goal_sequences) {
                int begin = env->goal_begin[i];
                int count = env->goal_begin[i + 1] - begin;
                env->goal_index[i] = (env->goal_index[i] + 1) % count;
                env->goal[i] = env->goals[begin + env->goal_index[i]];
            } else {
                int p = env->pos[i];
                int c = env->component[p];
                assert(c >= 0 && "Lifelong agent must start on a free cell");
                int begin = env->offsets[c];
                int count = env->offsets[c + 1] - begin;
                int* candidates = env->points + begin;
                if (env->num_possible_goals) {
                    candidates = env->possible_goals;
                    count = env->num_possible_goals;
                }
                assert(count > 1 || (count == 1 && candidates[0] != p));
                int goal;
                do {
                    goal = candidates[rand_r(&env->rng) % count];
                } while (goal == p);
                env->goal[i] = goal;
            }
        }
    }
    env->tick++;
    int window = POGEMA_THROUGHPUT_WINDOW;
    int sample = env->tick - 2 * window;
    if (env->on_target == 2) {
        int slot = (env->tick - 1) % window;
        int previous = env->tick > window ? env->delivery_history[slot] : 0;
        env->rolling_deliveries = env->deliveries - previous;
        env->delivery_history[slot] = env->deliveries;
        if (sample >= 0) {
            env->throughput_samples[sample] = env->rolling_deliveries;
        }
    }
    int solved = env->on_target == 0 ? env->completed == env->num_agents :
        env->on_target == 1 && on_goals == env->num_agents;
    if (env->on_target == 1 && solved) {
        env->deliveries = env->num_agents;
        for (int i = 0; i < env->num_agents; i++) {
            env->agents[i].rewards[0] = 1;
        }
    }
    env->boundary_reached = solved || env->tick >= env->max_episode_steps;
    int64_t solve_sum = 0;
    int last_solve = 0;
    for (int i = 0; i < env->num_agents; i++) {
        env->last_active[i] = env->active[i];
        env->terminated[i] = env->on_target == 0 ? !env->active[i] : solved;
        env->truncated[i] = env->tick >= env->max_episode_steps;
        env->agents[i].terminals[0] = env->terminated[i] || env->truncated[i];
        if (env->on_target == 2) {
            continue;
        }
        if (env->solve_time[i] < 0 && (env->was_on_goal[i] || env->boundary_reached)) {
            env->solve_time[i] = env->tick - 1;
        }
        if (env->on_target == 1 && !env->was_on_goal[i] && !env->boundary_reached) {
            env->solve_time[i] = -1;
        }
        if (env->boundary_reached) {
            solve_sum += env->solve_time[i] + 1;
            if (env->solve_time[i] + 1 > last_solve) {
                last_solve = env->solve_time[i] + 1;
            }
        }
    }
    if (env->boundary_reached) {
        float success = env->on_target == 0 ? (float)env->completed / env->num_agents :
            (float)on_goals / env->num_agents;
        env->log.perf += env->on_target == 2 ?
            (float)env->deliveries / ((float)env->tick * env->num_agents) : success;
        env->log.score += solved;
        env->log.episode_length += env->tick;
        env->log.throughput += (float)env->deliveries / env->tick;
        if (env->progress_mode) {
            int family = env->progress_family;
            int slot = env->progress_mode == 1 ? 0 : family + 1;
            env->log.topology_episodes[slot]++;
            env->log.topology_arrivals[slot] += env->deliveries;
            if (env->progress_mode == 2) {
                float score = (float)env->deliveries / env->num_agents;
                if (!env->progress_seen[family]) {
                    env->progress_fast[family] = env->progress_slow[family] = score;
                    env->progress_seen[family] = 1;
                }
                env->progress_fast[family] += 0.25f * (score - env->progress_fast[family]);
                env->progress_slow[family] += 0.05f * (score - env->progress_slow[family]);
            }
        }
        if (env->on_target == 2 && sample >= 0) {
            int* counts = env->throughput_samples;
            qsort(counts, sample + 1, sizeof(int), pogema_compare_delivery_counts);
            int lower = sample / 10;
            int fraction = sample % 10;
            int upper = lower + (fraction != 0);
            env->log.throughput_p10_32 +=
                (counts[lower] + (counts[upper] - counts[lower]) * (fraction / 10.0f)) /
                window;
        }
        if (env->on_target != 2) {
            env->log.ISR += success;
            env->log.CSR += solved;
            if (env->on_target == 1) {
                env->log.SoC += solve_sum;
                env->log.makespan += last_solve;
            }
        }
        env->log.n++;
    }
    pogema_observe(env);
}

void puf_step(Env* env) {
    pogema_step(env);
    if (!env->boundary_reached) {
        return;
    }
    for (int i = 0; i < env->num_agents; i++) {
        memcpy(env->final_observations + (size_t)i * OBS_SIZE,
            env->agents[i].observations, OBS_SIZE * sizeof(float));
    }
    puf_reset(env);
    env->boundary_reached = 1;
    for (int i = 0; i < env->num_agents; i++) {
        env->agents[i].terminals[0] = 1;
    }
}

int pogema_option(Dict* cfg, const char* key, const char* a,
        const char* b, const char* c) {
    DictItem* item = dict_find(cfg, key);
    if (!item) {
        return 0;
    }
    if (item->str && item->str[0] && !isdigit((unsigned char)item->str[0])) {
        if (strcmp(item->str, a) == 0) {
            return 0;
        }
        if (strcmp(item->str, b) == 0) {
            return 1;
        }
        assert(strcmp(item->str, c) == 0 && "Unknown POGEMA option");
        return 2;
    }
    int value = item->value;
    assert(value == item->value && value >= 0 && value <= 2);
    return value;
}

int pogema_coordinates(Env* env, DictItem* item, int* out) {
    if (!item || !item->len) {
        assert(!item || !item->str || !item->str[0]);
        return 0;
    }
    assert(item->len % 2 == 0);
    for (int i = 0; i < item->len; i += 2) {
        int y = item->values[i];
        int x = item->values[i + 1];
        assert(y == item->values[i] && x == item->values[i + 1]);
        assert(y >= 0 && y < env->height && x >= 0 && x < env->width);
        out[i / 2] = (y + POGEMA_RADIUS) * env->stride + x + POGEMA_RADIUS;
    }
    return item->len / 2;
}

void puf_init(Env* env, Dict* kwargs) {
    Ini task = {0};
    Dict cfg = {0};
    dict_copy(&cfg, kwargs);
    DictItem* path = dict_find(&cfg, "task_path");
    if (path && path->str && path->str[0]) {
        puf_ini_load_file(&task, path->str);
        Dict* section = puf_ini_section(&task, "env", 0);
        for (int i = 0; i < section->size; i++) {
            DictItem* item = &section->items[i];
            puf_ini_set(&cfg, item->key, item->str);
        }
    }
    env->num_agents = dict_get(&cfg, "num_agents");
    env->size = dict_get(&cfg, "size");
    env->density = dict_get(&cfg, "density");
    env->max_episode_steps = dict_get(&cfg, "max_episode_steps");
    env->collision_system = pogema_option(&cfg, "collision_system",
        "priority", "block_both", "soft");
    env->on_target = pogema_option(&cfg, "on_target", "finish", "nothing", "restart");
    env->empty_outside = dict_get(&cfg, "empty_outside");
    DictItem* blocked_cost = dict_find(&cfg, "blocked_move_cost");
    env->blocked_move_cost = blocked_cost ? blocked_cost->value : 0;
    assert(env->blocked_move_cost >= 0 && isfinite(env->blocked_move_cost));
    DictItem* route_reward = dict_find(&cfg, "local_route_reward");
    env->local_route_reward = route_reward ? route_reward->value : 0;
    assert(env->local_route_reward >= 0 && isfinite(env->local_route_reward));
    assert(!env->local_route_reward || !env->blocked_move_cost);
    env->map_generator = pogema_option(&cfg, "map_generator", "random", "maze", "warehouse");
    DictItem* width = dict_find(&cfg, "width");
    DictItem* height = dict_find(&cfg, "height");
    assert((width && width->value > 0) == (height && height->value > 0));
    env->width = width && width->value > 0 ? width->value : env->size;
    env->height = height && height->value > 0 ? height->value : env->size;
    if (env->map_generator == 2 && !(width && width->value > 0)) {
        assert(env->size <= 8388608);
        int h = env->size > 32 ? env->size : 32;
        while (2LL * h * pogema_warehouse_side(h + h / 2) < env->num_agents) {
            h += 4;
        }
        env->height = h;
        env->width = h + h / 2;
    }
    DictItem* radius = dict_find(&cfg, "obs_radius");
    assert(!radius || radius->value == 0 || radius->value == POGEMA_RADIUS);
    DictItem* observation = dict_find(&cfg, "observation_type");
    assert(!observation || (observation->str && strcmp(observation->str, "auto") == 0) ||
        pogema_option(&cfg, "observation_type", "default", "POMAPF", "MAPF") ==
        POGEMA_OBSERVATION);
    assert(POGEMA_RADIUS >= 1 && POGEMA_RADIUS <= 128);
    assert(POGEMA_OBSERVATION >= 0 && POGEMA_OBSERVATION <= 2);
    DictItem* starts = dict_find(&cfg, "agents_xy");
    DictItem* targets = dict_find(&cfg, "targets_xy");
    DictItem* lengths = dict_find(&cfg, "goal_lengths");
    DictItem* pool_starts = dict_find(&cfg, "possible_agents_xy");
    DictItem* pool_goals = dict_find(&cfg, "possible_targets_xy");
    int target_count = targets ? targets->len / 2 : 0;
    int pool_start_count = pool_starts ? pool_starts->len / 2 : 0;
    int pool_goal_count = pool_goals ? pool_goals->len / 2 : 0;
    int mapped_starts[26];
    int mapped_goals[26];
    for (int i = 0; i < 26; i++) {
        mapped_starts[i] = -1;
        mapped_goals[i] = -1;
    }
    FILE* map = NULL;
    DictItem* map_path = dict_find(&cfg, "map_path");
    int special = 0;
    int obstacles = 0;
    if (map_path && map_path->str && map_path->str[0]) {
        map = fopen(map_path->str, "r");
        assert(map && "Cannot open POGEMA map_path");
        env->has_map = 1;
        env->width = 0;
        env->height = 0;
        int row_width = 0;
        for (int ch = fgetc(map); ; ch = fgetc(map)) {
            if (ch == EOF || isspace(ch)) {
                if (row_width) {
                    assert(!env->width || env->width == row_width);
                    env->width = row_width;
                    env->height++;
                    row_width = 0;
                }
                if (ch == EOF) {
                    break;
                }
                continue;
            }
            assert(ch == '.' || ch == '#' || ch == '@' || ch == '$' ||
                ch == '!' || (ch >= 'a' && ch <= 'z') || (ch >= 'A' && ch <= 'Z'));
            obstacles += ch == '#';
            special |= ch == '@' || ch == '$' || ch == '!';
            if (ch >= 'a' && ch <= 'z') {
                mapped_starts[ch - 'a'] = 1;
            }
            row_width++;
        }
        assert(env->width > 0 && env->height > 0);
        env->density = (double)obstacles / ((double)env->width * env->height);
        rewind(map);
    }
    int inferred = 0;
    for (int i = 0; i < 26; i++) {
        inferred += mapped_starts[i] >= 0;
        mapped_starts[i] = -1;
    }
    if (inferred) {
        env->num_agents = inferred;
    } else if (env->num_agents == 0 && starts && starts->len) {
        env->num_agents = starts->len / 2;
    }
    assert(env->num_agents > 0 && env->num_agents <= POGEMA_MAX_AGENTS);
    assert(env->width > 0 && env->height > 0);
    assert(env->width <= 8388608 && env->height <= 8388608);
    env->size = env->width > env->height ? env->width : env->height;
    env->stride = env->width + 2 * POGEMA_RADIUS;
    env->rows = env->height + 2 * POGEMA_RADIUS;
    assert((int64_t)env->stride * env->rows <= INT32_MAX / 16);
    env->cells = env->stride * env->rows;
    if (POGEMA_OBSERVATION == 2) {
        assert(env->width == POGEMA_MAP_WIDTH && env->height == POGEMA_MAP_HEIGHT);
    }
    if (env->map_generator) {
        assert(!env->has_map && !(starts && starts->len) && !target_count &&
            !pool_start_count && !pool_goal_count &&
            "Procedural maps cannot use fixed maps, coordinates, or task pools");
    }
    int warehouse_starts = 0;
    int warehouse_goals = 0;
    if (env->map_generator == 2) {
        assert(env->width >= 16 && env->height >= 16 && "Warehouse requires at least 16x16 cells");
        int side = pogema_warehouse_side(env->width);
        int storage = env->width - 2 * side;
        int face_rows = 2 * (env->height / 4);
        warehouse_starts = 2 * side * env->height;
        warehouse_goals = face_rows * storage;
        int min_goals = face_rows * (storage - pogema_warehouse_sections(storage) + 1);
        assert(warehouse_starts >= env->num_agents && min_goals >= env->num_agents &&
            "Warehouse too small for distinct starts/goals: reduce agents or increase size");
    }
    if (env->map_generator == 1) {
        DictItem* corridor = dict_find(&cfg, "maze_corridor_width");
        double w = corridor ? corridor->value : 1;
        assert(w >= 1 && w <= env->width - 2 && w <= env->height - 2);
        env->maze_corridor_width = w;
        assert(env->maze_corridor_width == w);
        DictItem* loops = dict_find(&cfg, "maze_loop_fraction");
        env->maze_loop_fraction = loops ? loops->value : 0.05;
        assert(env->maze_loop_fraction >= 0 && env->maze_loop_fraction <= 1);
        int cols = (env->width - 1) / (env->maze_corridor_width + 1);
        int rows = (env->height - 1) / (env->maze_corridor_width + 1);
        int64_t nodes = cols * rows;
        int extra = env->maze_loop_fraction * (cols - 1) * (rows - 1) + 0.5;
        int64_t free_cells = nodes * env->maze_corridor_width * env->maze_corridor_width +
            (nodes - 1 + extra) * env->maze_corridor_width;
        assert(free_cells >= 2 * env->num_agents &&
            "Maze too small for distinct starts/goals: reduce agents or increase loops/size");
    }
    int map_pool_capacity = special ? env->width * env->height : 0;
    int goal_capacity = target_count + inferred;
    size_t words = (size_t)(9 + env->has_map) * env->cells + 1 + goal_capacity +
        pool_start_count + pool_goal_count + (size_t)2 * map_pool_capacity +
        warehouse_starts + warehouse_goals;
    size_t throughput_words = env->on_target == 2 &&
        env->max_episode_steps >= 2 * POGEMA_THROUGHPUT_WINDOW ?
        env->max_episode_steps - 2 * POGEMA_THROUGHPUT_WINDOW + 1 : 0;
    size_t final_words = (size_t)env->num_agents * OBS_SIZE;
    env->memory = (int*)calloc(words + throughput_words + final_words, sizeof(int));
    assert(env->memory && sizeof(float) == sizeof(int));
    env->obstacles = env->memory;
    env->occupancy = env->obstacles + env->cells;
    env->component = env->occupancy + env->cells;
    env->points = env->component + env->cells;
    env->offsets = env->points + env->cells;
    env->queue = env->offsets + env->cells + 1;
    env->counts = env->queue + env->cells;
    env->head = env->counts + env->cells;
    env->tail = env->head + env->cells;
    env->base_map = env->tail + env->cells;
    env->goals = env->base_map + (env->has_map ? env->cells : 0);
    env->possible_starts = env->goals + goal_capacity;
    env->possible_goals = env->possible_starts + pool_start_count + map_pool_capacity +
        warehouse_starts;
    env->throughput_samples = env->memory + words;
    env->final_observations = (float*)(env->throughput_samples + throughput_words);
    if (map) {
        int index = 0;
        for (int ch = fgetc(map); ch != EOF; ch = fgetc(map)) {
            if (isspace(ch)) {
                continue;
            }
            int p = (index / env->width + POGEMA_RADIUS) * env->stride +
                index % env->width + POGEMA_RADIUS;
            env->base_map[p] = ch == '#';
            if (ch >= 'a' && ch <= 'z') {
                mapped_starts[ch - 'a'] = p;
            } else if (ch >= 'A' && ch <= 'Z') {
                mapped_goals[ch - 'A'] = p;
            }
            if (special && (ch == '.' || ch == '@' || isalpha(ch))) {
                env->possible_starts[env->num_possible_starts++] = p;
            }
            if (special && (ch == '.' || ch == '$' || isalpha(ch))) {
                env->possible_goals[env->num_possible_goals++] = p;
            }
            index++;
        }
        fclose(map);
    }
    int mapped_count = 0;
    int mapped_target_count = 0;
    for (int i = 0; i < 26; i++) {
        if (mapped_starts[i] >= 0) {
            env->fixed_start[mapped_count++] = mapped_starts[i];
        }
        if (mapped_goals[i] >= 0) {
            env->goals[mapped_target_count++] = mapped_goals[i];
        }
    }
    assert(mapped_count == mapped_target_count);
    if (mapped_count) {
        assert(!special && !(starts && starts->len) && !(targets && targets->len));
        env->num_agents = mapped_count;
        target_count = mapped_count;
        env->fixed_starts = mapped_count;
    } else {
        assert(!starts || starts->len / 2 <= POGEMA_MAX_AGENTS);
        env->fixed_starts = pogema_coordinates(env, starts, env->fixed_start);
        target_count = pogema_coordinates(env, targets, env->goals);
    }
    if (env->num_agents == 0 && env->fixed_starts) {
        env->num_agents = env->fixed_starts;
    }
    assert(env->num_agents > 0 && env->num_agents <= POGEMA_MAX_AGENTS);
    env->has_goal_sequences = target_count > 0;
    if (!target_count) {
        env->fixed_starts = 0;
    }
    assert(!env->fixed_starts || env->fixed_starts >= env->num_agents);
    int num_lengths = lengths && (lengths->str ? lengths->str[0] != 0 :
        (lengths->len || lengths->value != 0)) ? (lengths->len ? lengths->len : 1) : 0;
    if (env->has_goal_sequences) {
        assert(!num_lengths || num_lengths >= env->num_agents);
        int offset = 0;
        for (int i = 0; i < env->num_agents; i++) {
            env->goal_begin[i] = offset;
            double length = num_lengths ?
                (lengths->len ? lengths->values[i] : lengths->value) : 1;
            assert(length >= 1 && length <= target_count);
            int count = length;
            assert(count == length && count > 0 && (env->on_target != 2 || count >= 2));
            offset += count;
            assert(offset <= target_count);
        }
        env->goal_begin[env->num_agents] = offset;
        assert(offset <= target_count);
    } else {
        assert(target_count == 0 && !num_lengths);
    }
    if (pool_start_count) {
        env->num_possible_starts =
            pogema_coordinates(env, pool_starts, env->possible_starts);
    }
    if (pool_goal_count) {
        env->num_possible_goals = pogema_coordinates(env, pool_goals, env->possible_goals);
    }
    if (!env->fixed_starts && env->num_possible_starts && env->num_possible_goals) {
        assert(env->num_possible_starts >= env->num_agents);
        assert(env->num_possible_goals >= env->num_agents);
    }
    assert(env->density >= 0 && env->density <= 1 && env->max_episode_steps > 0);
    for (int i = 0; i < env->num_agents; i++) {
        env->agents[i].policy = 0;
        env->agents[i].action_mask = NULL;
    }
    dict_clear(&cfg);
    puf_ini_free(&task);
}

void pogema_passing_rooms(Env* env, int columns, unsigned seed, int near) {
    assert(env->on_target == 2 && !env->blocked_move_cost && !env->local_route_reward &&
        POGEMA_OBSERVATION != 2);
    int cells = env->cells;
    int stride = env->stride;
    int* map = (int*)calloc((size_t)3 * cells + 2 * env->num_agents, sizeof(int));
    env->base_map = map;
    env->passing_distances = map + cells;
    env->goals = map + 3 * cells;
    env->has_map = 1;
    env->fixed_starts = env->num_agents;
    env->has_goal_sequences = 1;
    for (int p = 0; p < cells; p++) {
        map[p] = 1;
    }
    for (int i = 0; i < env->num_agents; i++) {
        int origin = (POGEMA_RADIUS + 3 * (i / columns)) * stride +
            POGEMA_RADIUS + 10 * (i % columns);
        unsigned layout = rand_r(&seed);
        int row = layout & 1;
        int right = (layout & 2) != 0;
        int center = 3 + (layout >> 2) % 3;
        int reach = 2 + ((layout >> 8) & 1);
        int start_x = near ? center + (right ? 1 : -1) : 8 * right;
        int target_x = near ? center + (right ? -reach : reach) : 8 - start_x;
        int blocker = i % 2 ? -1 : center;
        env->fixed_start[i] = origin + row * stride + start_x;
        env->goal_begin[i] = 2 * i;
        for (int g = 0; g < 2; g++) {
            int goal_x = g ? start_x : target_x;
            env->goals[2 * i + g] = origin + row * stride + goal_x;
            int* distance = env->passing_distances + g * cells;
            for (int y = 0; y < 2; y++) {
                for (int x = 0; x <= 8; x++) {
                    int p = origin + y * stride + x;
                    map[p] = y == row && x == blocker ? 2 : 0;
                    int bypass = y == row && blocker > 0 &&
                        ((x < blocker && goal_x > blocker) ||
                            (x > blocker && goal_x < blocker));
                    distance[p] = abs(x - goal_x) + (y != row) + 2 * bypass;
                }
            }
        }
    }
    env->goal_begin[env->num_agents] = 2 * env->num_agents;
}

Env* my_vec_init(int* num_envs_out, int* starts, int* counts, Dict* vec, Dict* cfg) {
    int total = dict_get(vec, "total_agents");
    int buffers = dict_get(vec, "num_buffers");
    DictItem* generator = dict_find(cfg, "map_generator");
    int mixed = generator && generator->str && !strcmp(generator->str, "mixed");
    Env first = {0};
    if (!mixed) {
        puf_init(&first, cfg);
    }
    int n = mixed ? dict_get(cfg, "num_agents") : first.num_agents;
    assert(n > 0 && buffers > 0 && total > 0 && total % buffers == 0 &&
        (total / buffers) % n == 0 && "Pogema needs whole worlds per rollout buffer");
    int worlds = total / n;
    int per_buffer = worlds / buffers;
    int quota[3] = {0};
    int passing = 0;
    float passing_reward = 0, passing_discount = 0;
    int width = 0, height = 0, span = 0;
    double loop_min = 0, loop_max = 0, density_max = 0;
    float progress_explore = 0;
    int warehouse_worlds = 0, warehouse_agents = 0;
    int practice_worlds = per_buffer;
    Dict warehouse = {0};
    Dict variants = {0};
    if (mixed) {
        const char* fixed[] = {"task_path", "map_path", "agents_xy", "targets_xy",
            "possible_agents_xy", "possible_targets_xy", "goal_lengths"};
        for (int i = 0; i < sizeof(fixed) / sizeof(*fixed); i++) {
            DictItem* item = dict_find(cfg, fixed[i]);
            assert((!item || (!item->len && (!item->str || !item->str[0]))) &&
                "Pogema mixed training needs generated worlds");
        }
        double warehouse_share = dict_get(cfg, "mix_warehouse_share");
        assert(warehouse_share >= 0 && warehouse_share < 1);
        if (warehouse_share) {
            double agents = dict_get(cfg, "mix_warehouse_agents");
            assert(agents >= 1 && agents <= POGEMA_MAX_AGENTS);
            warehouse_agents = agents;
            double slots = total / buffers * warehouse_share / warehouse_agents;
            warehouse_worlds = slots;
            int remaining = total / buffers - warehouse_worlds * warehouse_agents;
            assert(agents == warehouse_agents && slots == warehouse_worlds &&
                remaining > 0 && remaining % n == 0);
            practice_worlds = remaining / n;
            per_buffer = warehouse_worlds + practice_worlds;
            worlds = per_buffer * buffers;
            dict_copy(&warehouse, cfg);
            dict_set(&warehouse, "map_generator", 2);
            dict_set(&warehouse, "num_agents", warehouse_agents);
            dict_set(&warehouse, "width", dict_get(cfg, "mix_warehouse_width"));
            dict_set(&warehouse, "height", dict_get(cfg, "mix_warehouse_height"));
        }
        DictItem* weights = dict_find(cfg, "mix_weights");
        assert(weights && weights->len == 3 && "Expected open,wide,narrow weights");
        double sum = 0;
        for (int i = 0; i < 3; i++) {
            assert(weights->values[i] >= 0);
            sum += weights->values[i];
        }
        assert(sum > 0 && isfinite(sum));
        double cumulative = 0;
        int previous = 0;
        for (int i = 0; i < 3; i++) {
            cumulative += weights->values[i];
            int end = practice_worlds * (cumulative / sum) + 0.5;
            quota[i] = end - previous;
            previous = end;
        }
        width = dict_get(cfg, "width");
        height = dict_get(cfg, "height");
        assert((width > 0) == (height > 0));
        if (width <= 0) {
            width = height = dict_get(cfg, "size");
        }
        double size_span = dict_get(cfg, "mix_size_span");
        assert(size_span >= 0 && size_span <= 8388608 &&
            width > 0 && height > 0 && width + size_span <= 8388608 &&
            height + size_span <= 8388608);
        span = size_span;
        assert(span == size_span);
        loop_min = dict_get(cfg, "maze_loop_fraction");
        loop_max = dict_get(cfg, "mix_loop_fraction_max");
        density_max = dict_get(cfg, "mix_open_density_max");
        double fraction = dict_get(cfg, "mix_pass_fraction");
        passing_reward = dict_get(cfg, "mix_pass_reward");
        passing_discount = dict_get(cfg, "mix_pass_discount");
        assert(fraction >= 0 && fraction <= 1 && passing_reward >= 0 &&
            passing_discount > 0 && passing_discount <= 1);
        passing = quota[0] * fraction + 0.5;
        progress_explore = dict_get(cfg, "mix_progress_explore");
        assert(progress_explore >= 0 && progress_explore <= 1);
        assert(!progress_explore || (!passing && quota[0] > 0 && quota[0] < practice_worlds));
        assert(loop_min >= 0 && loop_min <= loop_max && loop_max <= 1);
        assert(density_max >= 0 && density_max <= 1);
        dict_copy(&variants, cfg);
    }
    Env* envs = (Env*)calloc(worlds, sizeof(Env));
    if (!mixed) {
        envs[0] = first;
    }
    for (int b = 0; b < buffers; b++) {
        starts[b] = b * per_buffer;
        counts[b] = per_buffer;
        int used[3] = {0};
        for (int w = 0; w < per_buffer; w++) {
            int i = starts[b] + w;
            Env* env = envs + i;
            if (!mixed) {
                if (i) {
                    env->rng = i;
                    puf_init(env, cfg);
                }
                continue;
            }
            if (w < warehouse_worlds) {
                env->rng = b * warehouse_worlds + w;
                puf_init(env, &warehouse);
                continue;
            }
            int family = -1;
            for (int j = 0; j < 3; j++) {
                if (used[j] < quota[j] && (family < 0 ||
                        (2LL * used[j] + 1) * quota[family] <
                        (2LL * used[family] + 1) * quota[j])) {
                    family = j;
                }
            }
            used[family]++;
            unsigned rng = (i + 1U) * 2654435761U;
            if (family == 0 && used[0] <= passing) {
                int columns = n < 8 ? n : 8;
                dict_set(&variants, "map_generator", 0);
                dict_set(&variants, "width", 10 * columns);
                dict_set(&variants, "height", 3 * ((n + columns - 1) / columns));
                dict_set(&variants, "density", 0);
                env->rng = i;
                puf_init(env, &variants);
                env->passing_reward = passing_reward;
                env->passing_discount = passing_discount;
                pogema_passing_rooms(env, columns, rng, dict_get(cfg, "mix_pass_near"));
                continue;
            }
            dict_set(&variants, "map_generator", family != 0);
            dict_set(&variants, "width", width + rand_r(&rng) % (span + 1));
            dict_set(&variants, "height", height + rand_r(&rng) % (span + 1));
            double u = rand_r(&rng) / ((double)RAND_MAX + 1);
            if (family) {
                dict_set(&variants, "maze_corridor_width", family == 1 ? 2 : 1);
                dict_set(&variants, "maze_loop_fraction", loop_min + u * (loop_max - loop_min));
            } else {
                dict_set(&variants, "density", u * density_max);
            }
            env->rng = i;
            if (warehouse_worlds) {
                env->rng += buffers * warehouse_worlds;
            }
            puf_init(env, &variants);
            if (progress_explore) {
                assert(env->on_target == 2 && !env->blocked_move_cost && !env->local_route_reward);
                env->progress_mode = family ? 2 : 1;
                env->progress_explore = progress_explore;
                env->progress_rng = i * 2654435761U;
                env->progress_loop_min = loop_min;
                env->progress_loop_max = loop_max;
                int x = (env->width - 1) / 2, y = (env->height - 1) / 2;
                assert(!family || (env->width >= 5 && env->height >= 5 &&
                    2LL * x * y - 1 >= 2LL * n));
            }
        }
    }
    dict_clear(&variants);
    dict_clear(&warehouse);
    *num_envs_out = worlds;
    return envs;
}

static const Color pogema_night_floor = {0x12, 0x18, 0x1C, 255};
static const Color pogema_night_white = {0xE9, 0xEF, 0xF0, 255};
static const Color pogema_night_slate = {0x30, 0x3D, 0x45, 255};
static const Color pogema_night_lime = {0xC4, 0xE8, 0x6B, 255};
static const Color pogema_night_peach = {0xFF, 0xAC, 0x78, 255};

static Rectangle pogema_sprite_part(Rectangle cell, float x, float y, float w, float h) {
    float unit = cell.width / 32.0f;
    return (Rectangle){cell.x + x * unit, cell.y + y * unit, w * unit, h * unit};
}

static void pogema_sprite_rect(Rectangle cell, int x, int y, int w, int h, Color color) {
    DrawRectangleRec(pogema_sprite_part(cell, x, y, w, h), color);
}

static void pogema_draw_rover(Rectangle cell) {
    Color rubber = pogema_night_floor;
    Color shell = pogema_night_white;
    bool detailed = cell.width >= 24;
    if (detailed) {
        for (int y = 6; y <= 24; y += 9) {
            DrawRectangleRounded(pogema_sprite_part(cell, 2, y, 5, 5), 0.6f, 4, rubber);
            DrawRectangleRounded(pogema_sprite_part(cell, 25, y, 5, 5), 0.6f, 4, rubber);
        }
    }
    DrawRectangleRounded(pogema_sprite_part(cell, 5, 2, 22, 29), 0.65f, 8, rubber);
    DrawRectangleRounded(pogema_sprite_part(cell, 6, 3, 20, 26), 0.65f, 8, shell);
    DrawRectangleRounded(pogema_sprite_part(cell, 8, 5, 16, 8), 0.85f, 6, rubber);
    float unit = cell.width / 32.0f;
    Color light = pogema_night_lime;
    DrawCircleV((Vector2){cell.x + 12 * unit, cell.y + 9 * unit}, 1.8f * unit, light);
    DrawCircleV((Vector2){cell.x + 20 * unit, cell.y + 9 * unit}, 1.8f * unit, light);
    if (detailed) {
        DrawRectangleRounded(pogema_sprite_part(cell, 9, 16, 14, 9), 0.35f, 4,
            pogema_night_slate);
        DrawCircleV((Vector2){cell.x + 16 * unit, cell.y + 14 * unit}, 2.4f * unit, rubber);
    }
}

static void pogema_draw_rack(Rectangle cell, int cargo, bool joins_left, bool joins_right) {
    int start = joins_left ? 0 : 2;
    int end = joins_right ? 32 : 30;
    pogema_sprite_rect(cell, start, 2, end - start, 28, pogema_night_slate);
    pogema_sprite_rect(cell, 1, 5, 30, 22, pogema_night_floor);
    if (!cargo) {
        pogema_sprite_rect(cell, 5, 12, 22, 2, pogema_night_slate);
        pogema_sprite_rect(cell, 5, 20, 22, 2, pogema_night_slate);
        return;
    }
    Color box = ColorAlphaBlend(pogema_night_slate, pogema_night_peach, Fade(WHITE, 0.30f));
    Color pale_box = ColorAlphaBlend(pogema_night_slate, pogema_night_peach, Fade(WHITE, 0.50f));
    pogema_sprite_rect(cell, 5, 7, 12, 18, box);
    pogema_sprite_rect(cell, 19, 7, 8, cargo == 2 ? 18 : 9, pale_box);
    if (cell.width >= 24) {
        pogema_sprite_rect(cell, 10, 7, 2, 18, pale_box);
    }
}

static void pogema_draw_goal(Vector2 center, float tile, Color color) {
    Rectangle cell = {center.x - tile * 0.5f, center.y - tile * 0.5f, tile, tile};
    for (int i = 0; i < 2; i++) {
        for (int j = 0; j < 2; j++) {
            pogema_sprite_rect(cell, i ? 22 : 4, j ? 25 : 4, 6, 3, color);
            pogema_sprite_rect(cell, i ? 25 : 4, j ? 22 : 4, 3, 6, color);
        }
    }
}

void puf_render(Env* env) {
    if (!env->rendering) {
#ifdef PLATFORM_WEB
        SetConfigFlags(FLAG_MSAA_4X_HINT);
        InitWindow(800, 780, "POGEMA");
#else
        SetConfigFlags(FLAG_WINDOW_RESIZABLE | FLAG_MSAA_4X_HINT);
        InitWindow(800, 780, "POGEMA");
        SetWindowMinSize(400, 400);
#endif
        SetTargetFPS(30);
        env->rendering = 1;
        if (env->map_generator == 2) {
            env->rover_heading = calloc(env->num_agents, sizeof(*env->rover_heading));
            assert(env->rover_heading);
        }
    }
#ifdef POGEMA_WEB_SPEED_SLIDER
    env->render_sps = pogema_web_speed();
#else
    for (int speed = 0; speed <= 4; speed++) {
        if (IsKeyPressed(KEY_ZERO + speed)) {
            env->render_sps = speed;
        }
    }
#endif
    if (IsKeyPressed(KEY_TAB)) {
        env->selected = (env->selected + 1) % env->num_agents;
    }
    if (IsKeyDown(KEY_LEFT_SHIFT)) {
        int action = 0;
        if (IsKeyDown(KEY_UP) || IsKeyDown(KEY_W)) {
            action = 1;
        } else if (IsKeyDown(KEY_DOWN) || IsKeyDown(KEY_S)) {
            action = 2;
        } else if (IsKeyDown(KEY_LEFT) || IsKeyDown(KEY_A)) {
            action = 3;
        } else if (IsKeyDown(KEY_RIGHT) || IsKeyDown(KEY_D)) {
            action = 4;
        }
        env->agents[env->selected].actions[0] = action;
    }
    Color background = {19, 23, 25, 255};
    Color grid = {58, 76, 82, 180};
    Color wall = {157, 208, 221, 255};
    Color agent = {83, 177, 157, 255};
    Color accent = {211, 83, 125, 255};
    Color text = {220, 231, 231, 255};
    Color muted = {133, 157, 163, 255};
    int width = GetScreenWidth();
    int height = GetScreenHeight();
    int border = env->map_generator != 2;
    if (!border) {
        background = pogema_night_floor;
        grid = Fade(pogema_night_slate, 0.60f);
#ifdef PLATFORM_WEB
        grid = pogema_night_slate;
#endif
        accent = pogema_night_lime;
        text = pogema_night_white;
    }
    int origin = POGEMA_RADIUS - border;
    int cols = env->width + 2 * border;
    int rows = env->height + 2 * border;
#ifdef PLATFORM_WEB
    const float top_padding = 77, bottom_padding = 46, side_padding = 16;
#else
    const float top_padding = 82, bottom_padding = 60, side_padding = 32;
#endif
    float map_height = height - top_padding - bottom_padding;
    float tile = fminf((width - 2 * side_padding) / cols, map_height / rows);
    float left = (width - cols * tile) * 0.5f;
    float top = top_padding + (map_height - rows * tile) * 0.5f;
    float right = left + cols * tile;
    float bottom = top + rows * tile;
    BeginDrawing();
    ClearBackground(background);
    DrawText("POGEMA", 32, 22, 20, text);
    const char* stats = TextFormat("%d agents   %d / %d   %d steps/s",
        env->num_agents, env->tick, env->max_episode_steps,
        env->render_sps ? env->render_sps : POGEMA_DEFAULT_SPS);
    DrawText(stats, width - 32 - MeasureText(stats, 16), 25, 16, muted);
    DrawText(TextFormat("Agent %02d", env->selected), 32, 49, 16, accent);
    DrawText("Local observation", 128, 49, 16, muted);
    if (env->on_target == 2 && env->tick >= POGEMA_THROUGHPUT_WINDOW) {
        DrawText(TextFormat("Last 32 ticks: %.2f deliveries/tick",
            (float)env->rolling_deliveries / POGEMA_THROUGHPUT_WINDOW), 32, 65, 14, muted);
    }
    Color staging = Fade(pogema_night_slate, 0.48f);
    Color service = Fade(pogema_night_slate, 0.30f);
    int side = border ? 0 : pogema_warehouse_side(cols);
    if (!border && width >= 560) {
        DrawText("Side staging  /  Shelf-face goals", width - 273, 49, 14, muted);
    }
    for (int y = 0; y < rows; y++) {
        for (int x = 0; x < cols; x++) {
            int p = (y + origin) * env->stride + x + origin;
            if (env->obstacles[p]) {
                if (!border) {
                    int variant = (x * 37 + y * 17) % 11;
                    pogema_draw_rack((Rectangle){left + x * tile, top + y * tile,
                        tile, tile}, variant < 2 ? 0 : variant < 5 ? 1 : 2,
                        x > 0 && env->obstacles[p - 1],
                        x + 1 < cols && env->obstacles[p + 1]);
                    continue;
                }
                Rectangle rect = {left + (x + 0.17f) * tile, top + (y + 0.17f) * tile,
                    tile * 0.66f, tile * 0.66f};
                DrawRectangleRounded(rect, 0.38f, 6, wall);
            } else if (!border) {
                int is_staging = x < side || x >= cols - side;
                if (is_staging || pogema_warehouse_face(env, p, y)) {
                    DrawRectangleRec((Rectangle){left + x * tile, top + y * tile,
                        tile, tile}, is_staging ? staging : service);
                }
            }
        }
    }
    for (int x = 0; x <= cols; x++) {
        DrawLineEx((Vector2){left + x * tile, top},
            (Vector2){left + x * tile, bottom}, 1, grid);
    }
    for (int y = 0; y <= rows; y++) {
        DrawLineEx((Vector2){left, top + y * tile},
            (Vector2){right, top + y * tile}, 1, grid);
    }
    int selected = env->selected;
    if (env->active[selected]) {
        int goal = env->goal[selected];
        Vector2 center = {
            left + (goal % env->stride - origin + 0.5f) * tile,
            top + (goal / env->stride - origin + 0.5f) * tile
        };
        if (border) {
            DrawRing(center, tile * 0.29f, tile * 0.38f, 0, 360, 48, accent);
        } else {
            pogema_draw_goal(center, tile, pogema_night_peach);
        }
        int pos = env->pos[selected];
        float x = left + (pos % env->stride - origin - POGEMA_RADIUS) * tile;
        float y = top + (pos / env->stride - origin - POGEMA_RADIUS) * tile;
        float side = POGEMA_VIEW * tile;
        Vector2 corners[4] = {{x, y}, {x + side, y},
            {x + side, y + side}, {x, y + side}};
        BeginScissorMode((int)ceilf(left), (int)ceilf(top),
            (int)(right - left), (int)(bottom - top));
        DrawRectangleRec((Rectangle){x, y, side, side}, Fade(accent, 0.035f));
        float dash = fmaxf(5, tile * 0.22f);
        for (int edge = 0; edge < 4; edge++) {
            Vector2 a = corners[edge];
            Vector2 b = corners[(edge + 1) % 4];
            for (float d = 0; d < side; d += dash * 1.8f) {
                float end = fminf(d + dash, side);
                Vector2 start = {a.x + (b.x - a.x) * d / side,
                    a.y + (b.y - a.y) * d / side};
                Vector2 finish = {a.x + (b.x - a.x) * end / side,
                    a.y + (b.y - a.y) * end / side};
                DrawLineEx(start, finish, 2, Fade(accent, 0.8f));
            }
        }
        EndScissorMode();
    }
    for (int i = 0; i < env->num_agents; i++) {
        if (!env->active[i]) {
            continue;
        }
        int p = env->pos[i];
        Vector2 center = {
            left + (p % env->stride - origin + 0.5f) * tile,
            top + (p / env->stride - origin + 0.5f) * tile
        };
        if (border) {
            DrawCircleV(center, tile * 0.32f, i == selected ? accent : agent);
        } else {
            if (i == selected) {
                DrawRing(center, tile * 0.42f, tile * 0.49f, 0, 360, 24, accent);
            }
            float size = tile * 0.86f;
            rlPushMatrix();
            rlTranslatef(center.x, center.y, 0);
            rlRotatef(90.0f * env->rover_heading[i], 0, 0, 1);
            pogema_draw_rover((Rectangle){-size * 0.5f, -size * 0.5f, size, size});
            rlPopMatrix();
        }
    }
    int footer_y = width < 560 ? height - 46 : height - 34;
    DrawText("TAB  select agent", 32, footer_y, 14, muted);
#ifndef POGEMA_WEB_SPEED_SLIDER
    DrawText("1-4  steps/s   0  default", 32, footer_y - 20, 14, muted);
#endif
    const char* controls = "SHIFT + arrows / WASD  move";
    DrawText(controls, width < 560 ? 32 : width - 32 - MeasureText(controls, 14),
        width < 560 ? height - 25 : footer_y, 14, muted);
    EndDrawing();
    puf_web_vsync();
}

void puf_close(Env* env) {
    if (env->passing_distances) {
        free(env->base_map);
    }
    free(env->memory);
    free(env->rover_heading);
    if (env->rendering) {
        CloseWindow();
    }
}

void puf_log(Log* log, Dict* out) {
    dict_set(out, "perf", log->perf);
    dict_set(out, "score", log->score);
    dict_set(out, "episode_length", log->episode_length);
    dict_set(out, "throughput", log->throughput);
    dict_set(out, "ISR", log->ISR);
    dict_set(out, "CSR", log->CSR);
    dict_set(out, "throughput_p10_32", log->throughput_p10_32);
    dict_set(out, "SoC", log->SoC);
    dict_set(out, "makespan", log->makespan);
    float total = 0;
    for (int i = 0; i <= POGEMA_PROGRESS_FAMILIES; i++) {
        total += log->topology_episodes[i];
    }
    if (total) {
        const char* names[] = {"open", "narrow_low", "narrow_high", "wide_low",
            "wide_high", "broad_low", "broad_high"};
        for (int i = 0; i <= POGEMA_PROGRESS_FAMILIES; i++) {
            char key[64];
            float episodes = log->topology_episodes[i];
            snprintf(key, sizeof(key), "practice/%s_share", names[i]);
            dict_set(out, key, episodes / total);
            snprintf(key, sizeof(key), "practice/%s_arrivals", names[i]);
            dict_set(out, key, episodes ? log->topology_arrivals[i] / episodes : 0);
        }
    }
    dict_set(out, "n", log->n);
}

// POGEMA native dynamics, based on Cognitive-AI-Systems/pogema 91bbceea.
// Copyright (c) 2022, Alexey Skrynnik. MIT license: see LICENSE alongside this file.
#include <assert.h>
#include <stdlib.h>
#include <string.h>
typedef float obs_t;
#include "pufferenv.h"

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
#define PUF_STEPS_PER_SEC (env.render_sps ? env.render_sps : 60)
#ifndef POGEMA_MAX_AGENTS
#define POGEMA_MAX_AGENTS 1024
#endif

struct Log {
    float perf;
    float score;
    float episode_return;
    float episode_length;
    float throughput;
    float ISR;
    float CSR;
    float ep_length;
    float avg_throughput;
    float SoC;
    float makespan;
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
    int map_generator; // 0 random obstacles, 1 maze
    int maze_corridor_width;
    double maze_loop_fraction;
    int tick;
    int completed;
    int deliveries;
    int selected;
    int rendering;
    int render_sps;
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
                obs[k] = env->obstacles[cell];
                obs[POGEMA_PLANE + k] = env->occupancy[cell] >= 0;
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

void puf_reset(Env* env) {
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
        if (env->fixed_starts) {
            for (int i = 0; i < env->num_agents; i++) {
                env->pos[i] = env->fixed_start[i];
                env->goal[i] = env->goals[env->goal_begin[i]];
                env->obstacles[env->pos[i]] = 0;
                env->obstacles[env->goal[i]] = 0;
            }
            pogema_components(env);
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
    env->completed = 0;
    env->deliveries = 0;
    env->boundary_reached = 0;
    pogema_observe(env);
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
    }
    if (env->collision_system == 0) {
        for (int i = 0; i < env->num_agents; i++) {
            int q = env->dest[i];
            if (env->active[i] && !env->obstacles[q] && env->occupancy[q] < 0) {
                env->occupancy[env->pos[i]] = -1;
                env->occupancy[q] = i;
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
                env->pos[i] = env->dest[i];
                env->occupancy[env->pos[i]] = i;
            }
        }
    }
    int on_goals = 0;
    for (int i = 0; i < env->num_agents; i++) {
        env->was_on_goal[i] = env->active[i] && env->pos[i] == env->goal[i];
    }
    for (int i = 0; i < env->num_agents; i++) {
        if (!env->was_on_goal[i]) {
            continue;
        }
        on_goals++;
        if (env->on_target == 1) {
            continue;
        }
        env->agents[i].rewards[0] = 1;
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
        env->log.episode_return += (float)env->deliveries / env->num_agents;
        env->log.episode_length += env->tick;
        env->log.throughput += (float)env->deliveries / env->tick;
        if (env->on_target == 2) {
            env->log.avg_throughput += (float)env->deliveries / env->max_episode_steps;
        } else {
            env->log.ISR += success;
            env->log.CSR += solved;
            env->log.ep_length += env->on_target == 0 ?
                (float)solve_sum / env->num_agents : env->tick;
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
    env->map_generator = pogema_option(&cfg, "map_generator", "random", "maze", "");
    assert(env->map_generator <= 1);
    DictItem* width = dict_find(&cfg, "width");
    DictItem* height = dict_find(&cfg, "height");
    assert((width && width->value > 0) == (height && height->value > 0));
    env->width = width && width->value > 0 ? width->value : env->size;
    env->height = height && height->value > 0 ? height->value : env->size;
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
    if (env->map_generator == 1) {
        assert(!env->has_map && !(starts && starts->len) && !target_count &&
            !pool_start_count && !pool_goal_count &&
            "Procedural mazes cannot use fixed maps, coordinates, or task pools");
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
        pool_start_count + pool_goal_count + (size_t)2 * map_pool_capacity;
    size_t final_words = (size_t)env->num_agents * OBS_SIZE;
    env->memory = (int*)calloc(words + final_words, sizeof(int));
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
    env->possible_goals = env->possible_starts + pool_start_count + map_pool_capacity;
    env->final_observations = (float*)(env->memory + words);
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

void puf_render(Env* env) {
    if (!env->rendering) {
        SetConfigFlags(FLAG_WINDOW_RESIZABLE | FLAG_MSAA_4X_HINT);
        InitWindow(800, 780, "POGEMA");
        SetWindowMinSize(400, 400);
        SetTargetFPS(30);
        env->rendering = 1;
    }
    for (int speed = 0; speed <= 4; speed++) {
        if (IsKeyPressed(KEY_ZERO + speed)) {
            env->render_sps = speed;
        }
    }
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
    Color grid = {111, 163, 177, 170};
    Color wall = {157, 208, 221, 255};
    Color agent = {83, 177, 157, 255};
    Color accent = {211, 83, 125, 255};
    Color text = {220, 231, 231, 255};
    Color muted = {133, 157, 163, 255};
    int width = GetScreenWidth();
    int height = GetScreenHeight();
    int cols = env->width + 2;
    int rows = env->height + 2;
    float tile = fminf((width - 64.0f) / cols, (height - 142.0f) / rows);
    float left = (width - cols * tile) * 0.5f;
    float top = 82 + (height - 142 - rows * tile) * 0.5f;
    float right = left + cols * tile;
    float bottom = top + rows * tile;
    BeginDrawing();
    ClearBackground(background);
    DrawText("POGEMA", 32, 22, 20, text);
    const char* stats = TextFormat("%d agents   %d / %d   %d steps/s",
        env->num_agents, env->tick, env->max_episode_steps,
        env->render_sps ? env->render_sps : 60);
    DrawText(stats, width - 32 - MeasureText(stats, 16), 25, 16, muted);
    DrawText(TextFormat("Agent %02d", env->selected), 32, 49, 16, accent);
    DrawText("Local observation", 128, 49, 16, muted);
    // Include the actual enclosing wall, not a fabricated decorative border.
    for (int y = 0; y < rows; y++) {
        for (int x = 0; x < cols; x++) {
            int p = (y + POGEMA_RADIUS - 1) * env->stride + x + POGEMA_RADIUS - 1;
            if (env->obstacles[p]) {
                Rectangle rect = {left + (x + 0.17f) * tile, top + (y + 0.17f) * tile,
                    tile * 0.66f, tile * 0.66f};
                DrawRectangleRounded(rect, 0.38f, 6, wall);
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
            left + (goal % env->stride - POGEMA_RADIUS + 1.5f) * tile,
            top + (goal / env->stride - POGEMA_RADIUS + 1.5f) * tile
        };
        DrawRing(center, tile * 0.29f, tile * 0.38f, 0, 360, 48, accent);
        int pos = env->pos[selected];
        float x = left + (pos % env->stride - 2 * POGEMA_RADIUS + 1) * tile;
        float y = top + (pos / env->stride - 2 * POGEMA_RADIUS + 1) * tile;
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
            left + (p % env->stride - POGEMA_RADIUS + 1.5f) * tile,
            top + (p / env->stride - POGEMA_RADIUS + 1.5f) * tile
        };
        DrawCircleV(center, tile * 0.32f, i == selected ? accent : agent);
    }
    int footer_y = width < 560 ? height - 46 : height - 34;
    DrawText("TAB  select agent", 32, footer_y, 14, muted);
    DrawText("1-4  steps/s   0  default", 32, footer_y - 20, 14, muted);
    const char* controls = "SHIFT + arrows / WASD  move";
    DrawText(controls, width < 560 ? 32 : width - 32 - MeasureText(controls, 14),
        width < 560 ? height - 25 : footer_y, 14, muted);
    EndDrawing();
    puf_web_vsync();
}

void puf_close(Env* env) {
    free(env->memory);
    if (env->rendering) {
        CloseWindow();
    }
}

void puf_log(Log* log, Dict* out) {
    dict_set(out, "perf", log->perf);
    dict_set(out, "score", log->score);
    dict_set(out, "episode_return", log->episode_return);
    dict_set(out, "episode_length", log->episode_length);
    dict_set(out, "throughput", log->throughput);
    dict_set(out, "ISR", log->ISR);
    dict_set(out, "CSR", log->CSR);
    dict_set(out, "ep_length", log->ep_length);
    dict_set(out, "avg_throughput", log->avg_throughput);
    dict_set(out, "SoC", log->SoC);
    dict_set(out, "makespan", log->makespan);
    dict_set(out, "n", log->n);
}

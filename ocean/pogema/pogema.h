// POGEMA native dynamics, based on Cognitive-AI-Systems/pogema 91bbceea.
// Copyright (c) 2022, Alexey Skrynnik. MIT license: see LICENSE alongside this file.
#include <assert.h>
#include <stdlib.h>
#include <string.h>
typedef float obs_t;
#include "pufferenv.h"

#define POGEMA_RADIUS 5
#define POGEMA_VIEW (2 * POGEMA_RADIUS + 1)
#define POGEMA_PLANE (POGEMA_VIEW * POGEMA_VIEW)
#define OBS_SIZE (3 * POGEMA_PLANE)
#define ACT_SIZES {5}
#define NUM_ATNS 1
#define POGEMA_MAX_AGENTS 1024

struct Log {
    float perf;
    float score;
    float episode_return;
    float episode_length;
    float throughput;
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
    int stride;
    int cells;
    int max_episode_steps;
    int collision_system; // 0 priority, 1 block_both, 2 soft
    int on_target; // 0 finish, 1 nothing, 2 restart
    int empty_outside;
    float density;
    int tick;
    int completed;
    int deliveries;
    int selected;
    int rendering;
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
    int intended[POGEMA_MAX_AGENTS];
    int pos[POGEMA_MAX_AGENTS];
    int goal[POGEMA_MAX_AGENTS];
    int dest[POGEMA_MAX_AGENTS];
    int next[POGEMA_MAX_AGENTS];
    int prev[POGEMA_MAX_AGENTS];
    int active[POGEMA_MAX_AGENTS];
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
        memset(obs + 2 * POGEMA_PLANE, 0, POGEMA_PLANE * sizeof(float));
        int dy = env->goal[i] / env->stride - p / env->stride;
        int dx = env->goal[i] % env->stride - p % env->stride;
        dy = dy < -r ? -r : (dy > r ? r : dy);
        dx = dx < -r ? -r : (dx > r ? r : dx);
        obs[2 * POGEMA_PLANE + (dy + r) * POGEMA_VIEW + dx + r] = 1;
    }
}

void puf_reset(Env* env) {
    int r = POGEMA_RADIUS;
    int s = env->stride;
    int moves[4] = {-s, s, -1, 1};
    int free_cells = 0;
    int components = 0;
    int capacity = 0;
    int attempts = 0;
    // Regenerate maps that cannot hold distinct starts and targets per component.
    do {
        assert(attempts++ < 10 && "Not enough free cells: reduce density or agent count");
        for (int p = 0; p < env->cells; p++) {
            int y = p / s;
            int x = p % s;
            int inside = y >= r && y < r + env->size && x >= r && x < r + env->size;
            int wall = y == r - 1 || y == r + env->size ||
                x == r - 1 || x == r + env->size;
            env->obstacles[p] = wall || ((!env->empty_outside || inside) &&
                rand_r(&env->rng) / ((double)RAND_MAX + 1) < env->density);
            env->occupancy[p] = -1;
            env->component[p] = -1;
        }
        free_cells = 0;
        components = 0;
        capacity = 0;
        for (int y = r; y < r + env->size; y++) {
            for (int x = r; x < r + env->size; x++) {
                int p = y * s + x;
                if (env->obstacles[p] || env->component[p] >= 0) {
                    continue;
                }
                int begin = free_cells;
                int read = 0;
                int end = 1;
                env->queue[0] = p;
                env->component[p] = components;
                while (read < end) {
                    int cell = env->queue[read++];
                    env->points[free_cells++] = cell;
                    for (int d = 0; d < 4; d++) {
                        int q = cell + moves[d];
                        if (!env->obstacles[q] && env->component[q] < 0) {
                            env->component[q] = components;
                            env->queue[end++] = q;
                        }
                    }
                }
                if (free_cells - begin == 1) {
                    free_cells = begin;
                    continue;
                }
                env->offsets[components++] = begin;
                capacity += (free_cells - begin) / 2;
            }
        }
    } while (capacity < env->num_agents);
    env->offsets[components] = free_cells;
    // Match upstream placing(): globally shuffle cells, pair within components,
    // and never place any initial target on another agent's start.
    memcpy(env->queue, env->points, free_cells * sizeof(int));
    for (int j = free_cells - 1; j > 0; j--) {
        int k = rand_r(&env->rng) % (j + 1);
        int tmp = env->queue[j];
        env->queue[j] = env->queue[k];
        env->queue[k] = tmp;
    }
    for (int c = 0; c < components; c++) {
        env->counts[c] = env->offsets[c + 1] - env->offsets[c];
        env->head[c] = -1;
    }
    int placed = 0;
    int assigned = 0;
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
            env->active[i] = 1;
            env->occupancy[p] = i;
        }
    }
    assert(assigned == env->num_agents);
    env->tick = 0;
    env->completed = 0;
    env->deliveries = 0;
    pogema_observe(env);
}

void puf_step(Env* env) {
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
        if (!env->active[i] || env->pos[i] != env->goal[i]) {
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
            int p = env->pos[i];
            int c = env->component[p];
            int begin = env->offsets[c];
            int count = env->offsets[c + 1] - begin;
            int goal;
            do {
                goal = env->points[begin + rand_r(&env->rng) % count];
            } while (goal == p);
            env->goal[i] = goal;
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
    if (solved || env->tick >= env->max_episode_steps) {
        float success = env->on_target == 0 ? (float)env->completed / env->num_agents :
            (float)on_goals / env->num_agents;
        env->log.perf += env->on_target == 2 ?
            (float)env->deliveries / (env->tick * env->num_agents) : success;
        env->log.score += solved;
        env->log.episode_return += (float)env->deliveries / env->num_agents;
        env->log.episode_length += env->tick;
        env->log.throughput += (float)env->deliveries / env->tick;
        env->log.n++;
        puf_reset(env);
        env->boundary_reached = 1;
        for (int i = 0; i < env->num_agents; i++) {
            env->agents[i].terminals[0] = 1;
        }
    } else {
        pogema_observe(env);
    }
}

void puf_init(Env* env, Dict* kwargs) {
    env->num_agents = dict_get(kwargs, "num_agents");
    env->size = dict_get(kwargs, "size");
    env->density = dict_get(kwargs, "density");
    env->max_episode_steps = dict_get(kwargs, "max_episode_steps");
    env->collision_system = dict_get(kwargs, "collision_system");
    env->on_target = dict_get(kwargs, "on_target");
    env->empty_outside = dict_get(kwargs, "empty_outside");
    assert(env->num_agents > 0 && env->num_agents <= POGEMA_MAX_AGENTS);
    assert(env->size >= 2 && env->size <= 1024);
    assert(env->num_agents <= env->size * env->size / 2);
    assert(env->density >= 0 && env->density < 1);
    assert(env->max_episode_steps > 0);
    assert(env->collision_system >= 0 && env->collision_system <= 2);
    assert(env->on_target >= 0 && env->on_target <= 2);
    env->stride = env->size + 2 * POGEMA_RADIUS;
    env->cells = env->stride * env->stride;
    env->memory = (int*)calloc(9 * env->cells + 1, sizeof(int));
    assert(env->memory);
    env->obstacles = env->memory;
    env->occupancy = env->obstacles + env->cells;
    env->component = env->occupancy + env->cells;
    env->points = env->component + env->cells;
    env->offsets = env->points + env->cells;
    env->queue = env->offsets + env->cells + 1;
    env->counts = env->queue + env->cells;
    env->head = env->counts + env->cells;
    env->tail = env->head + env->cells;
    for (int i = 0; i < env->num_agents; i++) {
        env->agents[i].policy = 0;
        env->agents[i].action_mask = NULL;
    }
}

void puf_render(Env* env) {
    if (!env->rendering) {
        InitWindow(1000, 850, "PufferLib POGEMA");
        SetTargetFPS(15);
        env->rendering = 1;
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
    float tile = 720.0f / env->size;
    BeginDrawing();
    ClearBackground((Color){6, 24, 24, 255});
    DrawText(TextFormat("POGEMA  step %d/%d  agent %d  deliveries %d",
        env->tick, env->max_episode_steps, env->selected, env->deliveries),
        20, 15, 22, RAYWHITE);
    DrawText("Tab: select agent   Shift + arrows/WASD: move", 20, 47, 18, GRAY);
    for (int y = 0; y < env->size; y++) {
        for (int x = 0; x < env->size; x++) {
            int p = (y + POGEMA_RADIUS) * env->stride + x + POGEMA_RADIUS;
            DrawRectangle(20 + x * tile, 90 + y * tile,
                fmaxf(1, tile - 1), fmaxf(1, tile - 1),
                env->obstacles[p] ? (Color){90, 105, 115, 255} : (Color){18, 48, 48, 255});
        }
    }
    for (int i = 0; i < env->num_agents; i++) {
        if (!env->active[i]) {
            continue;
        }
        Color color = ColorFromHSV((i * 137) % 360, 0.7f, 1);
        int gx = env->goal[i] % env->stride - POGEMA_RADIUS;
        int gy = env->goal[i] / env->stride - POGEMA_RADIUS;
        DrawRectangleLines(20 + gx * tile + tile * 0.1f, 90 + gy * tile + tile * 0.1f,
            fmaxf(1, tile * 0.8f), fmaxf(1, tile * 0.8f), color);
        int x = 20 + (env->pos[i] % env->stride - POGEMA_RADIUS) * tile + tile / 2;
        int y = 90 + (env->pos[i] / env->stride - POGEMA_RADIUS) * tile + tile / 2;
        DrawCircle(x, y, tile * 0.32f, color);
        if (i == env->selected) {
            DrawCircleLines(x, y, tile * 0.43f, WHITE);
        }
    }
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
    dict_set(out, "n", log->n);
}

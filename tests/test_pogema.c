// clang -O2 -I. -Isrc -Iraylib-5.5_macos/include tests/test_pogema.c \
//   raylib-5.5_macos/lib/libraylib.a -framework Cocoa -framework IOKit \
//   -framework CoreVideo -framework OpenGL -o /tmp/test_pogema && /tmp/test_pogema
#include "ocean/pogema/pogema.h"
#include <time.h>
#include <unistd.h>

Env env;
float observations[POGEMA_MAX_AGENTS][OBS_SIZE];
float actions[POGEMA_MAX_AGENTS];
float rewards[POGEMA_MAX_AGENTS];
float terminals[POGEMA_MAX_AGENTS];

int cell(int y, int x) {
    return (y + POGEMA_RADIUS) * env.stride + x + POGEMA_RADIUS;
}

void create(Dict* kwargs) {
    if (env.memory) {
        puf_close(&env);
    }
    memset(&env, 0, sizeof(env));
    puf_init(&env, kwargs);
    for (int i = 0; i < env.num_agents; i++) {
        env.agents[i].observations = observations[i];
        env.agents[i].actions = actions + i;
        env.agents[i].rewards = rewards + i;
        env.agents[i].terminals = terminals + i;
        actions[i] = 0;
    }
    puf_reset(&env);
}

void fixture(int mode, int target_mode, int count) {
    Dict kwargs = {0};
    dict_set(&kwargs, "num_agents", count);
    dict_set(&kwargs, "size", 8);
    dict_set(&kwargs, "density", 0);
    dict_set(&kwargs, "max_episode_steps", 256);
    dict_set(&kwargs, "collision_system", mode);
    dict_set(&kwargs, "on_target", target_mode);
    dict_set(&kwargs, "empty_outside", 1);
    create(&kwargs);
    dict_clear(&kwargs);
    for (int p = 0; p < env.cells; p++) {
        env.occupancy[p] = -1;
    }
    for (int i = 0; i < count; i++) {
        env.pos[i] = cell(2 + i / 6, i % 6 + 1);
        env.start[i] = env.pos[i];
        env.goal[i] = cell(7, i % 8);
        env.occupancy[env.pos[i]] = i;
    }
}

// Scalar oracle for upstream move_agents list ordering, independent of the
// native occupancy/list implementation. Exhaustive fixtures use three agents.
void reference_move(int mode, const int* positions, const int* action, int* result) {
    int moves[5] = {0, -env.stride, env.stride, -1, 1};
    int desired[3];
    int original[3];
    int order[3] = {0, 1, 2};
    int clock = 3;
    for (int i = 0; i < 3; i++) {
        desired[i] = original[i] = positions[i] + moves[action[i]];
        result[i] = positions[i];
    }
    if (mode == 0) {
        for (int i = 0; i < 3; i++) {
            int occupied = 0;
            for (int j = 0; j < 3; j++) {
                occupied |= result[j] == desired[i];
            }
            if (!occupied && !env.obstacles[desired[i]]) {
                result[i] = desired[i];
            }
        }
        return;
    }
    if (mode == 1) {
        for (int i = 0; i < 3; i++) {
            int blocked = env.obstacles[desired[i]];
            for (int j = 0; j < 3; j++) {
                blocked |= positions[j] == desired[i] ||
                    (i != j && desired[j] == desired[i]);
            }
            if (!blocked) {
                result[i] = desired[i];
            }
        }
        return;
    }
    for (int i = 0; i < 3; i++) {
        for (int j = 0; j < 3; j++) {
            if (i != j && original[i] == positions[j] && original[j] == positions[i]) {
                desired[i] = positions[i];
                order[i] = clock++;
            }
        }
    }
    for (int agent = 2; agent >= 0; agent--) {
        int conflicts = 0;
        for (int j = 0; j < 3; j++) {
            conflicts += desired[j] == desired[agent];
        }
        if (conflicts == 1 && !env.obstacles[desired[agent]]) {
            continue;
        }
        int i = agent;
        while (i >= 0) {
            desired[i] = -1;
            int displaced = -1;
            for (int j = 0; j < 3; j++) {
                if (desired[j] == positions[i] &&
                    (displaced < 0 || order[j] < order[displaced])) {
                    displaced = j;
                }
            }
            desired[i] = positions[i];
            order[i] = clock++;
            i = displaced;
        }
    }
    memcpy(result, desired, 3 * sizeof(int));
}

void exhaustive_collisions(void) {
    int cases = 0;
    for (int mode = 0; mode < 3; mode++) {
        fixture(mode, 0, 3);
        for (int k = 1; k <= 5; k++) {
            env.obstacles[cell(1, k)] = env.obstacles[cell(5, k)] = 1;
            env.obstacles[cell(k, 1)] = env.obstacles[cell(k, 5)] = 1;
        }
        env.obstacles[cell(3, 3)] = 1;
        int cells[8];
        int n = 0;
        for (int y = 2; y <= 4; y++) {
            for (int x = 2; x <= 4; x++) {
                if (y != 3 || x != 3) {
                    cells[n++] = cell(y, x);
                }
            }
        }
        for (int a = 0; a < 8; a++) {
            for (int b = 0; b < 8; b++) {
                for (int c = 0; c < 8; c++) {
                    if (a == b || a == c || b == c) {
                        continue;
                    }
                    int initial[3] = {cells[a], cells[b], cells[c]};
                    for (int code = 0; code < 125; code++) {
                        int action[3] = {code % 5, code / 5 % 5, code / 25};
                        int expected[3];
                        reference_move(mode, initial, action, expected);
                        for (int i = 0; i < 3; i++) {
                            env.occupancy[env.pos[i]] = -1;
                        }
                        for (int i = 0; i < 3; i++) {
                            env.pos[i] = initial[i];
                            env.occupancy[env.pos[i]] = i;
                            actions[i] = action[i];
                        }
                        env.tick = 0;
                        pogema_step(&env);
                        for (int i = 0; i < 3; i++) {
                            assert(env.pos[i] == expected[i]);
                            assert(env.occupancy[env.pos[i]] == i);
                        }
                        cases++;
                    }
                }
            }
        }
    }
    printf("Upstream collision oracle: %d exhaustive transitions passed\n", cases);
}

void mixed_worlds(void) {
    Ini ini = {0};
    puf_ini_load_env(&ini, "pogema", 0, NULL);
    Dict* cfg = puf_ini_section(&ini, "env", 0);
    Dict vec = {0};
    dict_set(&vec, "total_agents", 512);
    dict_set(&vec, "num_buffers", 2);
    dict_set(cfg, "num_agents", 32);
    dict_set(cfg, "size", 28);
    dict_set(cfg, "mix_size_span", 8);
    puf_ini_set(cfg, "on_target", "restart");
    for (int mode = 0; mode < 3; mode++) {
        puf_ini_set(cfg, "map_generator", mode == 2 ? "warehouse" : "mixed");
        if (mode == 1) {
            puf_ini_set(cfg, "mix_weights", "0,1,2");
        }
        int n, starts[2], counts[2];
        Env* worlds = my_vec_init(&n, starts, counts, &vec, cfg);
        assert(n == 16);
        for (int b = 0; b < 2; b++) {
            assert(starts[b] == 8 * b && counts[b] == 8);
            int kinds[3] = {0};
            for (int j = 0; j < counts[b]; j++) {
                int i = starts[b] + j;
                Env* world = worlds + i;
                assert(world->num_agents == 32 && world->rng == i);
                if (mode < 2) {
                    assert(world->width >= 28 && world->width <= 36);
                    assert(world->height >= 28 && world->height <= 36);
                    if (world->map_generator == 1) {
                        assert(world->maze_loop_fraction >= 0.05 &&
                            world->maze_loop_fraction <= 0.35);
                        assert(world->maze_corridor_width == 1 || world->maze_corridor_width == 2);
                        kinds[world->maze_corridor_width == 2 ? 1 : 2]++;
                    } else {
                        assert(world->map_generator == 0 && world->density <= 0.1);
                        kinds[0]++;
                    }
                } else {
                    assert(world->map_generator == 2);
                }
                for (int a = 0; a < world->num_agents; a++) {
                    world->agents[a].observations = observations[a];
                    world->agents[a].actions = actions + a;
                    world->agents[a].rewards = rewards + a;
                    world->agents[a].terminals = terminals + a;
                }
                puf_reset(world);
                puf_step(world);
                for (int a = 0; a < world->num_agents; a++) {
                    int pos = world->pos[a], goal = world->goal[a];
                    assert(world->occupancy[pos] == a && !world->obstacles[goal]);
                    assert(world->component[pos] == world->component[goal]);
                }
                puf_close(world);
            }
            if (mode == 0) {
                assert(kinds[0] == 2 && kinds[1] == 4 && kinds[2] == 2);
            } else if (mode == 1) {
                assert(kinds[0] == 0 && kinds[1] == 3 && kinds[2] == 5);
            }
        }
        free(worlds);
    }
    dict_clear(&vec);
    puf_ini_free(&ini);
}

void passing_progress(int near) {
    Ini ini = {0};
    puf_ini_load_env(&ini, "pogema", 0, NULL);
    Dict* cfg = puf_ini_section(&ini, "env", 0);
    Dict vec = {0};
    dict_set(&vec, "total_agents", 8);
    dict_set(&vec, "num_buffers", 1);
    dict_set(cfg, "num_agents", 2);
    dict_set(cfg, "mix_pass_fraction", 1);
    dict_set(cfg, "mix_pass_near", near);
    if (near) {
        dict_set(cfg, "mix_pass_reward", 0);
    }
    puf_ini_set(cfg, "map_generator", "mixed");
    puf_ini_set(cfg, "on_target", "restart");
    puf_ini_set(cfg, "collision_system", "soft");
    int n, start, count;
    Env* worlds = my_vec_init(&n, &start, &count, &vec, cfg);
    int rooms = 0;
    for (int i = 0; i < n; i++) {
        Env* world = worlds + i;
        if (!world->passing_distances) {
            puf_close(world);
            continue;
        }
        rooms++;
        for (int j = 0; j < 2; j++) {
            world->agents[j].observations = observations[j];
            world->agents[j].actions = actions + j;
            world->agents[j].rewards = rewards + j;
            world->agents[j].terminals = terminals + j;
            actions[j] = 0;
        }
        puf_reset(world);
        int stride = world->stride;
        int dx = world->goal[0] > world->pos[0] ? 1 : -1;
        int straight = dx > 0 ? 4 : 3;
        int* distance = world->passing_distances;
        int initial_distance = abs(world->goal[0] - world->pos[0]);
        assert(near ? initial_distance == 3 || initial_distance == 4 : initial_distance == 8);
        assert(distance[world->pos[0]] == initial_distance + 2);
        if (near) {
            assert(world->obstacles[world->pos[0] + dx] == 2);
        }
        while (world->obstacles[world->pos[0] + dx] == 0) {
            actions[0] = straight;
            pogema_step(world);
        }
        int p = world->pos[0];
        int visible = POGEMA_PLANE / 2 + dx;
        assert(observations[0][visible] == 0 &&
            observations[0][POGEMA_PLANE + visible] == 1);
        actions[0] = straight;
        pogema_step(world);
        float blocked = rewards[0];
        assert(world->pos[0] == p);
        int side = world->obstacles[p + stride] == 0 ? 2 : 1;
        actions[0] = side;
        pogema_step(world);
        assert(distance[world->pos[0]] == distance[p] - 1);
        assert(near ? rewards[0] == 0 && blocked == 0 : rewards[0] > blocked);
        actions[0] = straight;
        while (world->pos[0] % stride != world->goal[0] % stride) {
            pogema_step(world);
            if (near) {
                assert(rewards[0] == 0);
            }
        }
        actions[0] = 3 - side;
        pogema_step(world);
        float arrival = near ? 1.0f : 1.02f;
        assert(fabsf(rewards[0] - arrival) < 1e-6f && world->deliveries == 1);
        assert(world->goal_index[0] == 1 && world->goal[0] == world->fixed_start[0]);
        puf_reset(world);
        assert(world->goal_index[0] == 0 && distance[world->pos[0]] == initial_distance + 2);
        puf_close(world);
    }
    assert(rooms == 1);
    free(worlds);
    dict_clear(&vec);
    puf_ini_free(&ini);
}

void adaptive_practice(void) {
    Ini ini = {0};
    puf_ini_load_env(&ini, "pogema", 0, NULL);
    Dict* cfg = puf_ini_section(&ini, "env", 0);
    Dict vec = {0};
    dict_set(&vec, "total_agents", 8);
    dict_set(&vec, "num_buffers", 1);
    dict_set(cfg, "num_agents", 2);
    dict_set(cfg, "max_episode_steps", 64);
    dict_set(cfg, "mix_progress_explore", 0.2);
    puf_ini_set(cfg, "map_generator", "mixed");
    puf_ini_set(cfg, "on_target", "restart");
    int n, start, count;
    Env* worlds = my_vec_init(&n, &start, &count, &vec, cfg);
    int ordinary = 0;
    for (int i = 0; i < n; i++) {
        Env* world = worlds + i;
        for (int a = 0; a < 2; a++) {
            world->agents[a].observations = observations[a];
            world->agents[a].actions = actions + a;
            world->agents[a].rewards = rewards + a;
            world->agents[a].terminals = terminals + a;
            actions[a] = 0;
        }
        if (world->map_generator == 0) {
            ordinary++;
            puf_reset(world);
            world->tick = 63;
            puf_step(world);
            assert(world->map_generator == 0 && world->log.topology_episodes[0] == 1);
            puf_close(world);
            continue;
        }
        puf_reset(world);
        for (int j = 0; j < POGEMA_PROGRESS_FAMILIES; j++) {
            world->tick = 63;
            puf_step(world);
            assert(rewards[0] == 0 && rewards[1] == 0);
        }
        for (int j = 1; j <= POGEMA_PROGRESS_FAMILIES; j++) {
            assert(world->log.topology_episodes[j] == 1);
        }
        int improved = world->progress_family;
        int moves[] = {0, -world->stride, world->stride, -1, 1};
        for (int a = 1; a < 5; a++) {
            int p = world->pos[0] + moves[a];
            if (!world->obstacles[p] && world->occupancy[p] < 0) {
                world->goal[0] = p;
                actions[0] = a;
                break;
            }
        }
        world->tick = 63;
        puf_step(world);
        assert(rewards[0] == 1 && world->log.topology_arrivals[improved + 1] == 1);
        int targeted = 0;
        for (int j = 0; j < 80; j++) {
            puf_reset(world);
            targeted += world->progress_family == improved;
        }
        assert(targeted > 60 && targeted < 80);
        puf_close(world);
    }
    assert(ordinary == 1);
    free(worlds);
    dict_clear(&vec);
    puf_ini_free(&ini);
}

int main(void) {
    mixed_worlds();
    adaptive_practice();
    passing_progress(0);
    passing_progress(1);
    fixture(2, 2, 2);
    env.blocked_move_cost = 0.01f;
    actions[0] = 4;
    puf_step(&env);
    assert(env.pos[0] == cell(2, 1) && rewards[0] == -0.01f && rewards[1] == 0);
    actions[1] = 4;
    env.goal[0] = cell(2, 2);
    puf_step(&env);
    assert(env.pos[0] == cell(2, 2) && rewards[0] == 1 && rewards[1] == 0);
    env.obstacles[cell(1, 2)] = 1;
    actions[0] = 1;
    actions[1] = 0;
    puf_step(&env);
    assert(env.pos[0] == cell(2, 2) && rewards[0] == 0 && rewards[1] == 0);

    fixture(2, 2, 2);
    env.local_route_reward = 0.02f;
    env.goal[0] = cell(2, 6);
    actions[0] = 4;
    puf_step(&env);
    assert(env.pos[0] == cell(2, 1) && rewards[0] == 0 && rewards[1] == 0);
    actions[0] = 2;
    puf_step(&env);
    assert(env.pos[0] == cell(3, 1) && fabsf(rewards[0] - 0.02f) < 1e-6f);
    actions[0] = 1;
    puf_step(&env);
    assert(env.pos[0] == cell(2, 1) && fabsf(rewards[0] + 0.02f) < 1e-6f);
    env.obstacles[cell(1, 1)] = 1;
    env.obstacles[cell(3, 2)] = 1;
    actions[0] = 2;
    puf_step(&env);
    assert(env.pos[0] == cell(3, 1) && fabsf(rewards[0] + 0.02f) < 1e-6f);

    for (int mode = 0; mode < 3; mode++) {
        fixture(mode, 0, 2);
        actions[0] = 4;
        actions[1] = 3;
        puf_step(&env);
        assert(env.pos[0] == cell(2, 1) && env.pos[1] == cell(2, 2));

        fixture(mode, 0, 2);
        env.occupancy[env.pos[1]] = -1;
        env.pos[1] = cell(2, 3);
        env.occupancy[env.pos[1]] = 1;
        actions[0] = 4;
        actions[1] = 3;
        puf_step(&env);
        assert(env.pos[0] == cell(2, mode == 1 ? 1 : 2));
        assert(env.pos[1] == cell(2, 3));
    }
    fixture(2, 0, 3);
    env.obstacles[cell(2, 4)] = 1;
    actions[0] = actions[1] = actions[2] = 4;
    puf_step(&env);
    for (int i = 0; i < 3; i++) {
        assert(env.pos[i] == cell(2, i + 1));
    }

    fixture(2, 0, 4);
    int cycle[4] = {cell(2, 1), cell(2, 2), cell(3, 2), cell(3, 1)};
    for (int p = 0; p < env.cells; p++) {
        env.occupancy[p] = -1;
    }
    for (int i = 0; i < 4; i++) {
        env.pos[i] = cycle[i];
        env.occupancy[cycle[i]] = i;
    }
    actions[0] = 4;
    actions[1] = 2;
    actions[2] = 3;
    actions[3] = 1;
    puf_step(&env);
    for (int i = 0; i < 4; i++) {
        assert(env.pos[i] == cycle[(i + 1) % 4]);
        assert(env.occupancy[env.pos[i]] == i);
    }

    fixture(0, 0, 2);
    env.goal[0] = cell(2, 0);
    actions[0] = 3;
    puf_step(&env);
    assert(rewards[0] == 1 && terminals[0] == 1 && !env.active[0]);
    assert(env.occupancy[cell(2, 0)] == -1 && !env.boundary_reached);
    puf_step(&env);
    assert(rewards[0] == 0 && terminals[0] == 1);
    env.goal[1] = env.pos[1];
    puf_step(&env);
    assert(env.boundary_reached && rewards[1] == 1 && env.tick == 0);
    assert(terminals[0] == 1 && terminals[1] == 1 && env.log.perf == 1);
    assert(env.log.episode_length == 3);

    fixture(0, 1, 2);
    env.goal[0] = env.pos[0];
    puf_step(&env);
    assert(rewards[0] == 0 && terminals[0] == 0 && env.active[0]);
    env.goal[1] = env.pos[1];
    puf_step(&env);
    assert(rewards[0] == 1 && rewards[1] == 1 && env.boundary_reached);

    fixture(0, 2, 2);
    env.goal[0] = env.pos[0];
    int previous = env.goal[0];
    puf_step(&env);
    assert(rewards[0] == 1 && terminals[0] == 0);
    assert(env.goal[0] != previous && env.active[0] && !env.boundary_reached);
    env.max_episode_steps = 2;
    puf_step(&env);
    assert(env.boundary_reached && terminals[0] == 1 && terminals[1] == 1);

    fixture(0, 0, 2);
    env.goal[0] = cell(7, 7);
    pogema_observe(&env);
    if (POGEMA_OBSERVATION == 0) {
        int dy = POGEMA_RADIUS < 5 ? POGEMA_RADIUS : 5;
        int dx = POGEMA_RADIUS < 6 ? POGEMA_RADIUS : 6;
        assert(observations[0][2 * POGEMA_PLANE +
            (POGEMA_RADIUS + dy) * POGEMA_VIEW + POGEMA_RADIUS + dx] == 1);
    } else {
        assert(observations[0][POGEMA_XY] == 0 && observations[0][POGEMA_XY + 1] == 0);
        assert(observations[0][POGEMA_TARGET_XY] == 5);
        assert(observations[0][POGEMA_TARGET_XY + 1] == 6);
        if (POGEMA_OBSERVATION == 2) {
            assert(observations[0][POGEMA_GLOBAL_XY] == 2 + POGEMA_RADIUS);
            assert(observations[0][POGEMA_GLOBAL_XY + 1] == 1 + POGEMA_RADIUS);
            assert(observations[0][POGEMA_GLOBAL_TARGET_XY] == 7 + POGEMA_RADIUS);
            assert(observations[0][POGEMA_GLOBAL_TARGET_XY + 1] == 7 + POGEMA_RADIUS);
            for (int p = 0; p < env.cells; p++) {
                assert(observations[0][POGEMA_GLOBAL_MAP + p] == env.obstacles[p]);
            }
        }
    }
    assert(observations[0][POGEMA_PLANE + POGEMA_PLANE / 2] == 1);
    if (POGEMA_RADIUS >= 2) {
        assert(observations[0][POGEMA_RADIUS * POGEMA_VIEW + POGEMA_RADIUS - 2] == 1);
        assert(env.obstacles[POGEMA_RADIUS - 1] == 0);
    }

    fixture(0, 1, 2);
    env.goal[0] = env.pos[0];
    env.goal[1] = cell(3, 2);
    puf_step(&env);
    actions[0] = 3;
    actions[1] = 2;
    puf_step(&env);
    assert(rewards[0] == 0 && rewards[1] == 0);
    actions[0] = 4;
    actions[1] = 0;
    puf_step(&env);
    assert(env.boundary_reached && env.log.CSR == 1 && env.log.ISR == 1);
    assert(env.log.episode_length == 3 && env.log.SoC == 5 && env.log.makespan == 3);

    fixture(0, 0, 1);
    env.max_episode_steps = 1;
    env.goal[0] = env.pos[0];
    pogema_step(&env);
    assert(env.tick == 1 && !env.active[0] && env.boundary_reached);
    assert(env.terminated[0] == 1 && env.truncated[0] == 1 && rewards[0] == 1);
    assert(observations[0][POGEMA_PLANE + POGEMA_PLANE / 2] == 0);
    fixture(0, 0, 1);
    env.max_episode_steps = 1;
    env.goal[0] = env.pos[0];
    puf_step(&env);
    assert(env.tick == 0 && env.active[0] && env.boundary_reached);
    assert(env.terminated[0] == 1 && env.truncated[0] == 1 && rewards[0] == 1);
    assert(env.final_observations[POGEMA_PLANE + POGEMA_PLANE / 2] == 0);
    assert(observations[0][POGEMA_PLANE + POGEMA_PLANE / 2] == 1);
    fixture(0, 0, 2);
    env.max_episode_steps = 1;
    env.goal[0] = env.pos[0];
    puf_step(&env);
    assert(env.terminated[0] == 1 && env.terminated[1] == 0);
    assert(env.truncated[0] == 1 && env.truncated[1] == 1);
    assert(env.last_active[0] == 0 && env.last_active[1] == 1);
    assert(env.active[0] == 1 && env.active[1] == 1 && env.boundary_reached);

    Ini config = {0};
    puf_ini_load_env(&config, "pogema", 0, NULL);
    Dict* settings = puf_ini_section(&config, "env", 0);
    if (POGEMA_OBSERVATION != 2) {
        char map_path[] = "/tmp/pogema-map-XXXXXX";
        int fd = mkstemp(map_path);
        assert(fd >= 0);
        FILE* map = fdopen(fd, "w");
        fputs("a..A\n.##.\nb..B\n", map);
        fclose(map);
        dict_set_str(settings, "map_path", map_path);
        create(settings);
        assert(env.width == 4 && env.height == 3 && env.num_agents == 2);
        assert(env.pos[0] == cell(0, 0) && env.goal[0] == cell(0, 3));
        assert(env.pos[1] == cell(2, 0) && env.goal[1] == cell(2, 3));
        assert(env.obstacles[cell(1, 1)] && env.obstacles[cell(1, 2)]);
        actions[0] = actions[1] = 4;
        for (int t = 0; t < 3; t++) {
            pogema_step(&env);
        }
        assert(env.boundary_reached && rewards[0] == 1 && rewards[1] == 1);
        assert(env.log.episode_length == 3 && env.log.CSR == 1 && env.log.ISR == 1);
        map = fopen(map_path, "w");
        assert(map);
        fputs("@!$\n.!.\n", map);
        fclose(map);
        dict_set(settings, "num_agents", 2);
        create(settings);
        assert(env.num_possible_starts == 3 && env.num_possible_goals == 3);
        for (int t = 0; t < 64; t++) {
            puf_reset(&env);
            for (int i = 0; i < 2; i++) {
                assert(env.pos[i] == cell(0, 0) || env.pos[i] == cell(1, 0) ||
                    env.pos[i] == cell(1, 2));
                assert(env.goal[i] == cell(0, 2) || env.goal[i] == cell(1, 0) ||
                    env.goal[i] == cell(1, 2));
            }
            assert(env.pos[0] != env.pos[1] && env.goal[0] != env.goal[1]);
        }
        unlink(map_path);
        dict_set_str(settings, "map_path", "");
    }
    char task_path[] = "/tmp/pogema-task-XXXXXX";
    int task_fd = mkstemp(task_path);
    assert(task_fd >= 0);
    FILE* task = fdopen(task_fd, "w");
    fputs("[env]\nnum_agents=2\nwidth=8\nheight=8\ndensity=0\n"
        "max_episode_steps=4\non_target=restart\ncollision_system=soft\n"
        "agents_xy=0,0,7,7\ntargets_xy=0,1,0,0,7,6,7,7\ngoal_lengths=2,2\n", task);
    fclose(task);
    dict_set_str(settings, "task_path", task_path);
    create(settings);
    unlink(task_path);
    assert(env.fixed_starts == 2 && env.pos[0] == cell(0, 0));
    for (int t = 0; t < 4; t++) {
        actions[0] = t % 2 ? 3 : 4;
        puf_step(&env);
        assert(rewards[0] == 1 && rewards[1] == 0);
        assert(!env.terminated[0] && env.truncated[0] == (t == 3));
        assert(env.goal[0] == cell(0, t % 2 ? 1 : 0));
    }
    assert(env.boundary_reached && env.log.throughput == 1 && env.tick == 0);
    assert(env.log.throughput_p10_32 == 0);
    fixture(2, 2, 1);
    env.max_episode_steps = 70;
    for (int t = 1; t <= 70; t++) {
        env.goal[0] = t <= 48 ? env.pos[0] : cell(7, 7);
        pogema_step(&env);
        if (t == 32) {
            assert(env.rolling_deliveries == 32);
        }
    }
    assert(env.boundary_reached && env.rolling_deliveries == 10);
    assert(fabsf(env.log.throughput_p10_32 - 10.6f / 32) < 1e-6f);
    puf_reset(&env);
    assert(env.tick == 0 && env.rolling_deliveries == 0);
    dict_set_str(settings, "task_path", "");
    dict_set(settings, "num_agents", 1);
    dict_set(settings, "width", 8);
    dict_set(settings, "height", 8);
    dict_set(settings, "density", 0);
    dict_set(settings, "on_target", 2);
    dict_set(settings, "max_episode_steps", 1000);
    puf_ini_set(settings, "agents_xy", "0,0");
    puf_ini_set(settings, "targets_xy", "0,1,0,0");
    puf_ini_set(settings, "goal_lengths", "2");
    create(settings);
    actions[0] = 4;
    puf_step(&env);
    assert(rewards[0] == 1 && env.goal[0] == cell(0, 0));
    actions[0] = 3;
    puf_step(&env);
    assert(rewards[0] == 1 && env.goal[0] == cell(0, 1));
    puf_ini_set(settings, "agents_xy", "");
    create(settings);
    assert(!env.fixed_starts && env.has_goal_sequences);
    env.goal[0] = env.pos[0];
    pogema_step(&env);
    assert(rewards[0] == 1 && env.goal[0] == cell(0, 0));

    puf_ini_set(settings, "targets_xy", "");
    puf_ini_set(settings, "goal_lengths", "");
    puf_ini_set(settings, "possible_agents_xy", "0,0");
    puf_ini_set(settings, "possible_targets_xy", "0,1,0,2");
    create(settings);
    for (int delivery = 0; delivery < 4; delivery++) {
        int goal = env.goal[0];
        while (env.pos[0] != goal) {
            actions[0] = env.pos[0] < goal ? 4 : 3;
            puf_step(&env);
        }
        assert(rewards[0] == 1 && env.active[0] && !env.terminated[0]);
        assert(env.goal[0] == (goal == cell(0, 1) ? cell(0, 2) : cell(0, 1)));
    }
    puf_ini_free(&config);
    // Maze topology is checked on the actual walkable-cell graph, including
    // even/odd rectangles, single-junction mazes, and fully opened lattices.
    Dict maze = {0};
    dict_set(&maze, "num_agents", 2);
    dict_set(&maze, "size", 32);
    dict_set(&maze, "density", 0.3);
    dict_set(&maze, "max_episode_steps", 1024);
    dict_set(&maze, "collision_system", 0);
    dict_set(&maze, "on_target", 0);
    dict_set(&maze, "empty_outside", 1);
    puf_ini_set(&maze, "map_generator", "maze");
    int dimensions[4][2] = {{5, 5}, {32, 32}, {33, 27}, {64, 49}};
    double fractions[3] = {0, 0.05, 1};
    int maze_cases = 0;
    for (int shape = 0; shape < 4; shape++) {
        dict_set(&maze, "width", dimensions[shape][0]);
        dict_set(&maze, "height", dimensions[shape][1]);
        for (int w = 1; w <= 3; w++) {
            dict_set(&maze, "maze_corridor_width", w);
            for (int f = 0; f < 3; f++) {
                dict_set(&maze, "maze_loop_fraction", fractions[f]);
                create(&maze);
                int cols = (env.width - 1) / (w + 1);
                int rows = (env.height - 1) / (w + 1);
                int nodes = cols * rows;
                int extra = fractions[f] * (cols - 1) * (rows - 1) + 0.5;
                int passages = nodes - 1 + extra;
                for (int seed = 0; seed < 16; seed++) {
                    env.rng = seed;
                    puf_reset(&env);
                    int vertices = 0;
                    int edges = 0;
                    int component = env.component[env.pos[0]];
                    for (int y = 0; y < env.height; y++) {
                        for (int x = 0; x < env.width; x++) {
                            int p = cell(y, x);
                            if (x == 0 || y == 0 || x == env.width - 1 ||
                                y == env.height - 1) {
                                assert(env.obstacles[p]);
                            }
                            if (env.obstacles[p]) {
                                continue;
                            }
                            assert(env.component[p] == component);
                            vertices++;
                            edges += !env.obstacles[p + 1] +
                                !env.obstacles[p + env.stride];
                        }
                    }
                    assert(vertices == nodes * w * w + passages * w);
                    assert(edges == nodes * 2 * w * (w - 1) + passages * (3 * w - 1));
                    if (w == 1) {
                        assert(edges - vertices + 1 == extra);
                    }
                    for (int i = 0; i < env.num_agents; i++) {
                        assert(!env.obstacles[env.pos[i]] && !env.obstacles[env.goal[i]]);
                        assert(env.component[env.goal[i]] == component);
                        assert(env.occupancy[env.pos[i]] == i);
                        for (int j = 0; j < env.num_agents; j++) {
                            assert(env.pos[i] != env.goal[j]);
                            if (i != j) {
                                assert(env.pos[i] != env.pos[j]);
                                assert(env.goal[i] != env.goal[j]);
                            }
                        }
                    }
                    maze_cases++;
                }
                int saved_positions[2] = {env.pos[0], env.pos[1]};
                int saved_goals[2] = {env.goal[0], env.goal[1]};
                int* saved = malloc(env.cells * sizeof(int));
                memcpy(saved, env.obstacles, env.cells * sizeof(int));
                env.rng = 15;
                puf_reset(&env);
                assert(memcmp(saved, env.obstacles, env.cells * sizeof(int)) == 0);
                assert(memcmp(saved_positions, env.pos, sizeof(saved_positions)) == 0);
                assert(memcmp(saved_goals, env.goal, sizeof(saved_goals)) == 0);
                free(saved);
            }
        }
    }
    dict_set(&maze, "width", 5);
    dict_set(&maze, "height", 5);
    dict_set(&maze, "num_agents", 4);
    dict_set(&maze, "maze_corridor_width", 1);
    dict_set(&maze, "maze_loop_fraction", 1);
    create(&maze);
    puf_ini_set(&maze, "map_generator", "warehouse");
    dict_set(&maze, "width", 18);
    dict_set(&maze, "height", 16);
    create(&maze);
    assert(!env.obstacles[cell(0, 0)]);
    int gap_counts = 0;
    unsigned gap_positions = 0;
    dict_set(&maze, "width", 48);
    dict_set(&maze, "height", 32);
    dict_set(&maze, "num_agents", 192);
    dict_set(&maze, "on_target", 2);
    dict_set(&maze, "collision_system", 2);
    create(&maze);
    for (unsigned seed = 0; seed < 128; seed++) {
        env.rng = seed;
        puf_reset(&env);
        int face_cells = 0;
        for (int y = 0; y < 32; y++) {
            int gaps = 0;
            for (int x = 0; x < 48; x++) {
                int p = cell(y, x);
                int side = x < 6 || x >= 42;
                assert(env.obstacles[p] == 0 || env.obstacles[p] == 1);
                if (env.obstacles[p]) {
                    assert(!side && y % 4 == 2);
                } else {
                    assert(env.component[p] == env.component[cell(0, 0)]);
                    if (!side && y % 4 == 2) {
                        assert(env.obstacles[p - 1] && env.obstacles[p + 1]);
                        assert(abs(x - 18) <= 2 || abs(x - 30) <= 2);
                        if (x < 24) {
                            gap_positions |= 1U << (x - 16);
                        }
                        gaps++;
                    }
                    face_cells += (y > 0 && env.obstacles[cell(y - 1, x)]) ||
                        (y < 31 && env.obstacles[cell(y + 1, x)]);
                }
            }
            if (y % 4 == 2) {
                assert(gaps == 1 || gaps == 2);
                gap_counts |= 1 << gaps;
            }
        }
        assert(env.num_possible_goals == face_cells && env.num_possible_starts == 384);
        int taken[32][48] = {0};
        for (int i = 0; i < env.num_agents; i++) {
            int p = env.pos[i], g = env.goal[i];
            int x = p % env.stride - POGEMA_RADIUS;
            int gy = g / env.stride - POGEMA_RADIUS;
            int gx = g % env.stride - POGEMA_RADIUS;
            assert((x < 6 || x >= 42) && env.occupancy[p] == i);
            assert(gx >= 6 && gx < 42 && (gy % 4 == 1 || gy % 4 == 3));
            assert(!env.obstacles[g] && env.occupancy[g] == -1);
            assert(env.obstacles[cell(gy % 4 == 1 ? gy + 1 : gy - 1, gx)]);
            assert(!taken[gy][gx]++);
            for (int k = 0; k < POGEMA_PLANE; k++) {
                assert(observations[i][k] == 0 || observations[i][k] == 1);
            }
        }
    }
    assert(gap_counts == 6 && gap_positions == 31);
    int* warehouse_map = malloc(env.cells * sizeof(int));
    memcpy(warehouse_map, env.obstacles, env.cells * sizeof(int));
    env.rng = 127;
    puf_reset(&env);
    assert(memcmp(warehouse_map, env.obstacles, env.cells * sizeof(int)) == 0);
    free(warehouse_map);
    dict_set(&maze, "width", 0);
    dict_set(&maze, "height", 0);
    dict_set(&maze, "num_agents", 32);
    create(&maze);
    assert(env.width == 48 && env.height == 32);
    dict_set(&maze, "num_agents", 192);
    create(&maze);
    assert(env.width == 48 && env.height == 32);
    dict_set(&maze, "num_agents", 512);
    create(&maze);
    assert(env.width > 48 && env.height > 32);
    assert(env.num_possible_starts >= env.num_agents);
    int spawn = env.pos[0], goal = env.goal[0];
    env.occupancy[spawn] = -1;
    env.pos[0] = goal;
    env.occupancy[goal] = 0;
    puf_step(&env);
    int next = env.goal[0];
    assert(rewards[0] == 1 && env.active[0] && next != goal);
    assert(!env.obstacles[next] &&
        (env.obstacles[next - env.stride] || env.obstacles[next + env.stride]));
    printf("POGEMA warehouse topology and repeated task assignment passed\n");
    dict_clear(&maze);
    printf("POGEMA maze topology passed: %d seeded cases and dense small-maze placement\n",
        maze_cases);
    exhaustive_collisions();

    fixture(2, 2, 16);
    env.density = 0.3f;
    for (int seed = 0; seed < 64; seed++) {
        env.rng = seed;
        puf_reset(&env);
        for (int i = 0; i < env.num_agents; i++) {
            assert(env.occupancy[env.goal[i]] == -1);
            assert(env.component[env.pos[i]] == env.component[env.goal[i]]);
            for (int j = 0; j < i; j++) {
                assert(env.pos[i] != env.pos[j] && env.goal[i] != env.goal[j]);
            }
        }
    }
    int saved_pos[16];
    int saved_goal[16];
    int* saved_map = malloc(env.cells * sizeof(int));
    env.rng = 123;
    puf_reset(&env);
    memcpy(saved_pos, env.pos, sizeof(saved_pos));
    memcpy(saved_goal, env.goal, sizeof(saved_goal));
    memcpy(saved_map, env.obstacles, env.cells * sizeof(int));
    env.rng = 123;
    puf_reset(&env);
    assert(memcmp(saved_pos, env.pos, sizeof(saved_pos)) == 0);
    assert(memcmp(saved_goal, env.goal, sizeof(saved_goal)) == 0);
    assert(memcmp(saved_map, env.obstacles, env.cells * sizeof(int)) == 0);
    free(saved_map);
    clock_t start = clock();
    int steps = 10000;
    for (int t = 0; t < steps; t++) {
        for (int i = 0; i < env.num_agents; i++) {
            actions[i] = rand_r(&env.rng) % 5;
        }
        puf_step(&env);
        for (int i = 0; i < env.num_agents; i++) {
            assert(!env.obstacles[env.pos[i]]);
            assert(env.occupancy[env.pos[i]] == i);
            assert(env.component[env.goal[i]] == env.component[env.pos[i]]);
        }
    }
    double seconds = (double)(clock() - start) / CLOCKS_PER_SEC;
    printf("POGEMA behavior passed; random soft/lifelong rollout: %d steps, %.0f agent steps/s\n",
        steps, steps * env.num_agents / seconds);
    puf_close(&env);
    return 0;
}

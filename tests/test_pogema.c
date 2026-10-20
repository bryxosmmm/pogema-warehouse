// clang -O2 -I. -Isrc -Iraylib-5.5_macos/include tests/test_pogema.c \
//   raylib-5.5_macos/lib/libraylib.a -framework Cocoa -framework IOKit \
//   -framework CoreVideo -framework OpenGL -o /tmp/test_pogema && /tmp/test_pogema
#include "ocean/pogema/pogema.h"
#include <time.h>

Env env;
float observations[POGEMA_MAX_AGENTS][OBS_SIZE];
float actions[POGEMA_MAX_AGENTS];
float rewards[POGEMA_MAX_AGENTS];
float terminals[POGEMA_MAX_AGENTS];

int cell(int y, int x) {
    return (y + POGEMA_RADIUS) * env.stride + x + POGEMA_RADIUS;
}

void fixture(int mode, int target_mode, int count) {
    if (env.memory) {
        puf_close(&env);
    }
    memset(&env, 0, sizeof(env));
    Dict kwargs = {0};
    dict_set(&kwargs, "num_agents", count);
    dict_set(&kwargs, "size", 8);
    dict_set(&kwargs, "density", 0);
    dict_set(&kwargs, "max_episode_steps", 256);
    dict_set(&kwargs, "collision_system", mode);
    dict_set(&kwargs, "on_target", target_mode);
    dict_set(&kwargs, "empty_outside", 1);
    puf_init(&env, &kwargs);
    dict_clear(&kwargs);
    for (int i = 0; i < count; i++) {
        env.agents[i].observations = observations[i];
        env.agents[i].actions = actions + i;
        env.agents[i].rewards = rewards + i;
        env.agents[i].terminals = terminals + i;
        actions[i] = 0;
    }
    puf_reset(&env);
    for (int p = 0; p < env.cells; p++) {
        env.occupancy[p] = -1;
    }
    for (int i = 0; i < count; i++) {
        env.pos[i] = cell(2 + i / 6, i % 6 + 1);
        env.goal[i] = cell(7, i % 8);
        env.occupancy[env.pos[i]] = i;
    }
}

int main(void) {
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
    assert(observations[0][POGEMA_PLANE + POGEMA_PLANE / 2] == 1);
    assert(observations[0][2 * POGEMA_PLANE + 10 * POGEMA_VIEW + 10] == 1);
    assert(observations[0][5 * POGEMA_VIEW + 3] == 1); // left boundary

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

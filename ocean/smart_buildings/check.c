// SPDX-License-Identifier: Apache-2.0
// Native behavior checks. Link Raylib as for any Ocean CPU executable.
#include <assert.h>
#include "smart_buildings.h"

typedef struct {
    Env env;
    float observations[OBS_SIZE], actions[NUM_ATNS], reward, terminal;
    unsigned char mask[NUM_ATNS];
} Fixture;

static void initialize(Fixture* f, const char* scene, int horizon) {
    memset(f, 0, sizeof(*f));
    Dict kwargs = {0};
    dict_set_str(&kwargs, "scene_path", scene);
    dict_set(&kwargs, "episode_steps", horizon);
    puf_init(&f->env, &kwargs);
    dict_clear(&kwargs);
    f->env.agents[0].observations = f->observations;
    f->env.agents[0].actions = f->actions;
    f->env.agents[0].rewards = &f->reward;
    f->env.agents[0].terminals = &f->terminal;
    f->env.agents[0].action_mask = f->mask;
    puf_reset(&f->env);
    for (int i = 0; i < SB_RUN_CONTROLS; i++) {
        f->actions[i] = f->mask[i] ? 1.0f : 0.0f;
    }
}

static void test_padding_isolation_and_continuous_control(const char* scene) {
    Fixture a, b;
    initialize(&a, scene, 3);
    initialize(&b, scene, 3);
    for (int h = 0; h < NUM_ATNS; h++) {
        int active = b.mask[h];
        if (!active) {
            b.actions[h] = NAN; // An absent entity must never control a live actuator.
        }
    }
    puf_step(&a.env);
    puf_step(&b.env);
    assert(a.terminal == 0 && b.terminal == 0);
    assert(a.reward == b.reward);
    size_t grid_bytes = (size_t)SB_N(a.env.building->scene, SB_GRID) * sizeof(double);
    assert(memcmp(a.env.building->temperature, b.env.building->temperature, grid_bytes) == 0);

    int damper = SB_RUN_CONTROLS + 3 * SB_MAX_AHUS + 2;
    b.actions[damper] = 0.001f;
    puf_step(&a.env);
    puf_step(&b.env);
    // Fractional commands must remain continuous through normalization and hydraulics.
    assert(b.env.building->zone[0].damper > a.env.building->zone[0].damper);
    assert(b.env.building->zone[0].flow > a.env.building->zone[0].flow);
    assert(fabsf((b.observations[SB_Z_DAMPER] - a.observations[SB_Z_DAMPER]) - 0.001f) < 2e-6f);

    puf_step(&a.env);
    assert(a.terminal == 1 && a.env.boundary_reached == 1);
    assert(a.env.building->step == 0 && a.env.log.n == 1 && a.env.log.episode_length == 3);
    assert(a.reward < 0); // Autoreset must retain the last step's charged energy/comfort cost.
    const SbScene* s = a.env.building->scene;
    for (int i = 0; i < SB_N(s, SB_GRID); i++) {
        assert(a.env.building->temperature[i] == SB_P(s, SB_INITIAL_TEMP));
    }
    puf_step(&a.env);
    assert(a.terminal == 0 && a.env.boundary_reached == 0 && a.env.building->step == 1);
    puf_close(&b.env);
    puf_close(&a.env);
}

static void test_run_signals(const char* scene) {
    Fixture f;
    initialize(&f, scene, 8);
    for (int i = 0; i < SB_RUN_CONTROLS; i++) {
        f.actions[i] = 0;
    }
    puf_step(&f.env);
    double off_flow = f.env.building->zone[0].flow;
    assert(f.env.building->water_flow == 0);

    f.actions[0] = f.actions[SB_MAX_AHUS] = 0.0001f;
    puf_step(&f.env);
    assert(f.env.building->zone[0].flow > off_flow);
    assert(f.env.building->water_flow > 0);

    f.actions[0] = f.actions[SB_MAX_AHUS] = -0.0001f;
    puf_step(&f.env);
    assert(f.env.building->zone[0].flow == off_flow);
    assert(f.env.building->water_flow == 0);
    puf_close(&f.env);
}

static void test_tank_rate_limit_and_reference_reset(const char* scene) {
    SbScene* s = sb_scene_acquire(scene);
    assert(s);
    SbState* b = sb_state_create(s, 0);
    assert(b);
    float* actions = (float*)calloc((size_t)SB_N(s, SB_ACTIONS), sizeof(float));
    assert(actions);
    const SbField* fields = (const SbField*)s->array[SB_ACTION_FIELDS];
    double target = 0;
    for (int i = 0; i < SB_N(s, SB_ACTIONS); i++) {
        const SbField* f = fields + i;
        if (f->entity == SB_WATER_ENTITY && f->field == SB_ACT_TEMP) {
            actions[f->slot] = -1;
            target = f->mean;
        }
    }
    double initial = b->water_temperature;
    double expected = fmax(target, initial - SB_P(s, SB_COOLING_RATE) * SB_P(s, SB_DT) / 60.0);
    assert(sb_state_step(b, actions) == 0);
    assert(fabs(b->water_temperature - expected) < 1e-10);
    assert(b->water_flow == 0); // Categorical plant OFF disables delivered reheat water.
    double heating = b->zone[0].heating, cooling = b->zone[0].cooling;
    sb_state_reset(b);
    assert(b->zone[0].heating == heating && b->zone[0].cooling == cooling);
    assert(b->water_temperature == initial);

    // Invalid actions must not partially advance the physical or random state.
    SbRandom random = b->convection_rng;
    actions[0] = 2;
    assert(sb_state_step(b, actions) == -1 && b->step == 0);
    assert(b->water_temperature == initial &&
        memcmp(&random, &b->convection_rng, sizeof(random)) == 0);
    actions[0] = 0;
    actions[SB_N(s, SB_AHUS) + 1] = NAN;
    assert(sb_state_step(b, actions) == -1 && b->step == 0);
    assert(b->water_temperature == initial);
    free(actions);
    sb_state_destroy(b);
}

static int test_vector_seed_noise(const char* path) {
    SbScene* scene = sb_scene_acquire(path);
    assert(scene);
    SbState* reference = sb_state_create(scene, 0);
    assert(reference);
    scene = sb_scene_acquire(path);
    assert(scene);
    SbState* other = sb_state_create(scene, 5);
    assert(other);
    // The reference keeps its original RNG state; an ordinary vector ID
    // must not accidentally replay the same convection noise.
    int different = 0;
    for (int i = 0; i < 32; i++) {
        different |=
            sb_random_u32(&reference->convection_rng) != sb_random_u32(&other->convection_rng);
    }
    sb_state_destroy(other);
    sb_state_destroy(reference);
    return different;
}

int main(int argc, char** argv) {
    if (argc != 2) {
        fprintf(stderr, "Usage: %s path/to/exported-scenario.puf\n", argv[0]);
        return 2;
    }
    test_padding_isolation_and_continuous_control(argv[1]);
    test_run_signals(argv[1]);
    test_tank_rate_limit_and_reference_reset(argv[1]);
    if (!test_vector_seed_noise(argv[1])) {
        fprintf(stderr, "FAIL: vector seed 5 repeats the reference convection stream\n");
        return 1;
    }
    puts("PASS: inactive-entity isolation, continuous controls, autoreset reward/boundaries, tank "
         "rate limit, reset persistence, invalid-action atomicity, distinct vector noise");
    return 0;
}

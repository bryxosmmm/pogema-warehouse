// SPDX-License-Identifier: Apache-2.0
// Small C ABI for oracle comparisons and external native environment consumers.
#include "core.h"

#ifdef __cplusplus
extern "C" {
#endif

void* puf_sb_open(const char* path, uint32_t seed) {
    return sb_state_create(sb_scene_acquire(path), seed);
}

void puf_sb_close(void* state) {
    sb_state_destroy((SbState*)state);
}

void puf_sb_reset(void* state) {
    sb_state_reset((SbState*)state);
}

int puf_sb_step(void* state, const float* actions) {
    return sb_state_step((SbState*)state, actions);
}

int puf_sb_count(void* state, int count) {
    assert(count >= 0 && count < 16);
    return ((SbState*)state)->scene->header->count[count];
}

int puf_sb_timestep(void* state) {
    return ((SbState*)state)->step;
}

const float* puf_sb_observations(void* state) {
    return ((SbState*)state)->observation;
}

const double* puf_sb_temperatures(void* state) {
    return ((SbState*)state)->temperature;
}

const double* puf_sb_mass_temperatures(void* state) {
    return ((SbState*)state)->mass;
}

double puf_sb_reward(void* state) {
    return ((SbState*)state)->reward;
}

const char* puf_sb_error(void* state) {
    return ((SbState*)state)->error;
}

#ifdef __cplusplus
}
#endif

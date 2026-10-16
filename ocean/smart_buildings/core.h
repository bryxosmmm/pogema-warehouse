// SPDX-License-Identifier: Apache-2.0
// Native port of smart-buildings-2026/starter-kit, based on Google's simulator.
#ifndef PUFFER_SMART_BUILDINGS_CORE_H
#define PUFFER_SMART_BUILDINGS_CORE_H

#include "scene.h"
#include <assert.h>
#include <fcntl.h>
#include <math.h>
#include <pthread.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <sys/mman.h>
#include <sys/stat.h>
#include <unistd.h>

#define SB_I(s, section) ((const int32_t*)(s)->array[section])
#define SB_D(s, section) ((const double*)(s)->array[section])
#define SB_F(s, section) ((const float*)(s)->array[section])
#define SB_P(s, id) ((s)->header->parameter[id])
#define SB_N(s, id) ((s)->header->count[id])
#define SB_AIR_CAPACITY 1207.2
#define SB_WATER_CAPACITY 4180000.0

typedef struct SbScene {
    const SbHeader* header;
    const void* array[SB_SECTION_COUNT];
    void* mapping;
    size_t bytes;
    int32_t* solved_zone;
    char* path;
    unsigned references;
    struct SbScene* next;
} SbScene;

typedef struct {
    double temperature_setpoint, pressure, recirculation, flow, supply;
    int running, requests;
} SbAhu;

typedef struct {
    double temperature, heating, cooling, damper, reheat, flow, conductance;
} SbZone;

typedef struct {
    SbScene* scene;
    double *temperature, *mass, *uncoupled, *correction, *solve_work;
    double *dense, **dense_rows, *power, *zone_mean, *zone_power, *ahu_return;
    float* observation;
    SbAhu* ahu;
    SbZone* zone;
    unsigned char* occupants;
    double* occupancy;
    int32_t *swap_left, *swap_right;
    SbRandom convection_rng, occupancy_rng;
    int step, occupancy_step, water_running, water_requests;
    double water_temperature, water_setpoint, water_return, pump_head, water_flow;
    double tank_change, reward, episode_return, comfort_loss, energy_loss, carbon_loss;
    char error[256];
} SbState;

static pthread_mutex_t sb_scene_mutex = PTHREAD_MUTEX_INITIALIZER;
static SbScene* sb_scene_cache;

static SbScene* sb_scene_acquire(const char* path) {
    pthread_mutex_lock(&sb_scene_mutex);
    for (SbScene* s = sb_scene_cache; s; s = s->next) {
        if (strcmp(s->path, path)) {
            continue;
        }
        s->references++;
        pthread_mutex_unlock(&sb_scene_mutex);
        return s;
    }
    int fd = open(path, O_RDONLY);
    assert(fd >= 0);
    struct stat status;
    int result = fstat(fd, &status);
    assert(result == 0 && status.st_size >= (off_t)sizeof(SbHeader));
    void* mapping = mmap(NULL, status.st_size, PROT_READ, MAP_PRIVATE, fd, 0);
    close(fd);
    assert(mapping != MAP_FAILED);
    SbScene* s = (SbScene*)malloc(sizeof(SbScene));
    assert(s);
    *s = (SbScene){.header = (const SbHeader*)mapping,
        .mapping = mapping,
        .bytes = (size_t)status.st_size,
        .path = strdup(path),
        .references = 1,
        .next = sb_scene_cache};
    assert(s->path);
    assert(s->header->magic == SB_MAGIC && s->header->version == SB_VERSION &&
        s->header->endian == 0x01020304);
    for (int i = 0; i < SB_SECTION_COUNT; i++) {
        s->array[i] = (const char*)mapping + s->header->offset[i];
    }
    int n = SB_N(s, SB_SOLVED), z = SB_N(s, SB_ZONES), grid = SB_N(s, SB_GRID);
    int32_t* grid_zone = (int32_t*)malloc((size_t)grid * sizeof(int32_t));
    s->solved_zone = (int32_t*)malloc((size_t)n * sizeof(int32_t));
    assert(grid_zone && s->solved_zone);
    for (int i = 0; i < grid; i++) {
        grid_zone[i] = -1;
    }
    for (int j = 0; j < z; j++) {
        for (int k = SB_I(s, SB_ROOM_PTR)[j]; k < SB_I(s, SB_ROOM_PTR)[j + 1]; k++) {
            grid_zone[SB_I(s, SB_ROOM_INDEX)[k]] = j;
        }
    }
    for (int i = 0; i < n; i++) {
        s->solved_zone[i] = grid_zone[SB_I(s, SB_SOLVED_INDEX)[i]];
    }
    free(grid_zone);
    sb_scene_cache = s;
    pthread_mutex_unlock(&sb_scene_mutex);
    return s;
}

static uint32_t sb_random_u32(SbRandom* r) {
    if (r->index >= 624) {
        for (int i = 0; i < 624; i++) {
            uint32_t y = (r->state[i] & 0x80000000u) | (r->state[(i + 1) % 624] & 0x7fffffffu);
            r->state[i] = r->state[(i + 397) % 624] ^ (y >> 1) ^ ((y & 1) ? 0x9908b0dfu : 0);
        }
        r->index = 0;
    }
    uint32_t y = r->state[r->index++];
    y ^= y >> 11;
    y ^= (y << 7) & 0x9d2c5680u;
    y ^= (y << 15) & 0xefc60000u;
    return y ^ (y >> 18);
}

static double sb_random_double(SbRandom* r) {
    uint32_t a = sb_random_u32(r) >> 5, b = sb_random_u32(r) >> 6;
    return (a * 67108864.0 + b) / 9007199254740992.0;
}

static uint32_t sb_random_below(SbRandom* r, uint32_t n) {
    if (n <= 1) {
        return 0;
    }
    uint32_t mask = n - 1;
    mask |= mask >> 1;
    mask |= mask >> 2;
    mask |= mask >> 4;
    mask |= mask >> 8;
    mask |= mask >> 16;
    uint32_t value;
    do {
        value = sb_random_u32(r) & mask;
    } while (value >= n);
    return value;
}

static void sb_random_seed(SbRandom* r, uint32_t seed) {
    r->state[0] = seed;
    for (uint32_t i = 1; i < 624; i++) {
        r->state[i] = 1812433253u * (r->state[i - 1] ^ (r->state[i - 1] >> 30)) + i;
    }
    r->index = 624;
}

static void sb_random_stream_init(
    SbRandom* r, const SbRandom* reference, uint32_t seed, uint32_t domain) {
    if (!seed) {
        memcpy(r, reference, sizeof(*r));
        return;
    }
    sb_random_seed(r, seed ^ domain);
    // Seed zero reserves the exact reference snapshot. If another seed
    // recreates it, use the domain seed, which XOR mapping otherwise omits.
    if (memcmp(r, reference, sizeof(*r)) == 0) {
        sb_random_seed(r, domain);
    }
}

static const double* sb_clock(const SbState* e, int step) {
    return SB_D(e->scene, SB_CLOCK) + ((size_t)step + 1) * SB_CLOCK_WIDTH;
}

// NumPy's pairwise double sum, reading the same ordered advanced-index slice.
static double sb_room_sum(const double* field, const int32_t* index, int n) {
    if (n < 8) {
        double sum = -0.0;
        for (int i = 0; i < n; i++) {
            sum += field[index[i]];
        }
        return sum;
    }
    if (n <= 128) {
        double v[8];
        for (int j = 0; j < 8; j++) {
            v[j] = field[index[j]];
        }
        int i = 8;
        for (; i < n - 7; i += 8) {
            for (int j = 0; j < 8; j++) {
                v[j] += field[index[i + j]];
            }
        }
        double sum = ((v[0] + v[1]) + (v[2] + v[3])) + ((v[4] + v[5]) + (v[6] + v[7]));
        for (; i < n; i++) {
            sum += field[index[i]];
        }
        return sum;
    }
    int split = (n / 2) & ~7;
    return sb_room_sum(field, index, split) + sb_room_sum(field, index + split, n - split);
}

static void sb_zone_means(SbState* e) {
    const SbScene* s = e->scene;
    const int32_t *ptr = SB_I(s, SB_ROOM_PTR), *index = SB_I(s, SB_ROOM_INDEX);
    for (int z = 0; z < SB_N(s, SB_ZONES); z++) {
        e->zone_mean[z] = sb_room_sum(e->temperature, index + ptr[z], ptr[z + 1] - ptr[z]) /
            (ptr[z + 1] - ptr[z]);
    }
}

static void sb_update_occupancy(SbState* e, int step, const int32_t* order) {
    if (e->occupancy_step == step) {
        return;
    }
    const SbScene* s = e->scene;
    const double* clock = sb_clock(e, step);
    int people = SB_N(s, SB_OCCUPANTS), hour = (int)clock[5];
    for (int j = 0; j < SB_N(s, SB_ZONES); j++) {
        int z = order[j], count = 0;
        for (int p = 0; p < people; p++) {
            unsigned char* present = e->occupants + z * people + p;
            if (!clock[6]) {
                *present = 0;
            } else if (!*present) {
                if (hour >= SB_P(s, SB_ARRIVAL_START) && hour <= SB_P(s, SB_ARRIVAL_END) &&
                    sb_random_double(&e->occupancy_rng) < SB_P(s, SB_ARRIVAL_PROBABILITY)) {
                    *present = 1;
                }
            } else if (hour >= SB_P(s, SB_DEPARTURE_END)) {
                *present = 0;
            } else if (hour >= SB_P(s, SB_DEPARTURE_START) &&
                sb_random_double(&e->occupancy_rng) < SB_P(s, SB_DEPARTURE_PROBABILITY)) {
                *present = 0;
            }
            count += *present;
        }
        e->occupancy[z] = count;
    }
    e->occupancy_step = step;
}

static void sb_lu_solve(const SbScene* s, double* values, double* work) {
    int n = SB_N(s, SB_SOLVED);
    const int32_t *rp = SB_I(s, SB_PERM_ROW), *cp = SB_I(s, SB_PERM_COL);
    const int32_t *lp = SB_I(s, SB_LOWER_PTR), *li = SB_I(s, SB_LOWER_INDEX);
    const int32_t *up = SB_I(s, SB_UPPER_PTR), *ui = SB_I(s, SB_UPPER_INDEX);
    const double *lv = SB_D(s, SB_LOWER_VALUE), *uv = SB_D(s, SB_UPPER_VALUE);
    for (int i = 0; i < n; i++) {
        work[rp[i]] = values[i];
    }
    for (int i = 0; i < n; i++) {
        double x = work[i];
        for (int j = lp[i]; j < lp[i + 1] - 1; j++) {
            x -= lv[j] * work[li[j]];
        }
        work[i] = x; // SuperLU L is unit diagonal, stored last in sorted CSR rows.
    }
    for (int i = n - 1; i >= 0; i--) {
        double x = work[i];
        for (int j = up[i] + 1; j < up[i + 1]; j++) {
            x -= uv[j] * work[ui[j]];
        }
        work[i] = x / uv[up[i]];
    }
    for (int i = 0; i < n; i++) {
        values[i] = work[cp[i]];
    }
}

static double sb_pressure(const SbState* e, int a) {
    const SbAhu* ahu = e->ahu + a;
    return ahu->running
        ? fmax(ahu->pressure, SB_D(e->scene, SB_AHU_PARAMETERS)[a * SB_AHU_WIDTH + 5])
        : 0.0;
}

static double sb_water_pressure(const SbState* e) {
    return e->water_running ? e->pump_head * 0.098 : 0.0;
}

static void sb_observe(SbState* e) {
    const SbScene* s = e->scene;
    const SbField* fields = (const SbField*)s->array[SB_OBSERVATION_FIELDS];
    const float* aux = SB_F(s, SB_TIME_FEATURES) + ((size_t)e->step + 1) * SB_N(s, SB_AUX);
    double occupants = 0;
    for (int z = 0; z < SB_N(s, SB_ZONES); z++) {
        occupants += e->occupancy[z];
    }
    for (int i = 0; i < SB_N(s, SB_OBSERVATIONS); i++) {
        const SbField* f = fields + i;
        if (f->entity == SB_AUX_ENTITY) {
            e->observation[f->slot] = f->field == SB_N(s, SB_OCCUPANCY_AUX_INDEX)
                ? (float)((occupants - SB_P(s, SB_OCCUPANCY_NORMALIZER)) /
                      (SB_P(s, SB_OCCUPANCY_NORMALIZER) + 1.0))
                : aux[f->field];
        } else {
            // Preserve both protobuf float32 boundaries around normalization.
            double value = NAN;
            if (f->entity == SB_ZONE_ENTITY) {
                const SbZone* z = e->zone + f->index;
                switch (f->field) {
                    case SB_Z_TEMP:
                        value = z->temperature;
                        break;
                    case SB_Z_HEATING:
                        value = z->heating;
                        break;
                    case SB_Z_COOLING:
                        value = z->cooling;
                        break;
                    case SB_Z_DAMPER:
                        value = z->damper;
                        break;
                    case SB_Z_REHEAT:
                        value = z->reheat;
                        break;
                    case SB_Z_FLOW:
                        value = SB_D(s, SB_ZONE_PARAMETERS)[f->index * SB_ZONE_WIDTH];
                        break;
                }
            } else if (f->entity == SB_AHU_ENTITY) {
                const SbAhu* a = e->ahu + f->index;
                double max_flow = SB_D(s, SB_AHU_PARAMETERS)[f->index * SB_AHU_WIDTH + 4];
                switch (f->field) {
                    case SB_A_REQUESTS:
                        value = a->requests;
                        break;
                    case SB_A_PRESSURE_SET:
                    case SB_A_PRESSURE:
                        value = sb_pressure(e, f->index);
                        break;
                    case SB_A_FLOW_SET:
                    case SB_A_FLOW:
                        value = a->running ? a->flow : 0.0;
                        break;
                    // The reference sensor reports the setpoint, not the mixed/cooled supply.
                    case SB_A_TEMP:
                    case SB_A_TEMP_SET:
                        value = a->temperature_setpoint;
                        break;
                    case SB_A_SUPPLY_RUN:
                    case SB_A_EXHAUST_RUN:
                    case SB_A_RUN:
                        value = a->running;
                        break;
                    case SB_A_SUPPLY_SPEED:
                    case SB_A_DISCHARGE_SPEED:
                        value = a->flow / max_flow;
                        break;
                    case SB_A_OUTSIDE_FLOW:
                        value = (1.0 - a->recirculation) * a->flow;
                        break;
                    case SB_A_RECIRCULATION:
                        value = a->recirculation;
                        break;
                    case SB_A_OUTSIDE_TEMP:
                        value = sb_clock(e, e->step)[0];
                        break;
                }
            } else if (f->entity == SB_WATER_ENTITY) {
                switch (f->field) {
                    case SB_W_TEMP_SET:
                        value = e->water_setpoint;
                        break;
                    case SB_W_TEMP:
                        value = e->water_temperature;
                        break;
                    case SB_W_REQUESTS:
                        value = e->water_requests;
                        break;
                    case SB_W_RUN:
                    case SB_W_STATUS:
                        value = e->water_running;
                        break;
                    case SB_W_PRESSURE_SET:
                    case SB_W_PRESSURE:
                        value = sb_water_pressure(e);
                        break;
                }
            }
            value = (float)value;
            e->observation[f->slot] = f->scale > 0 ? (float)((value - f->mean) / f->scale) : 0;
        }
    }
}

static void sb_state_reset(SbState* e) {
    const SbScene* s = e->scene;
    e->step = 0;
    e->reward = e->episode_return = 0.0;
    e->comfort_loss = e->energy_loss = e->carbon_loss = 0;
    e->error[0] = 0;
    for (int i = 0; i < SB_N(s, SB_GRID); i++) {
        e->temperature[i] = SB_P(s, SB_INITIAL_TEMP);
    }
    for (int i = 0; i < SB_N(s, SB_SOLVED); i++) {
        e->mass[i] = SB_D(s, SB_MASS_COUPLING)[i] > 0 ? SB_P(s, SB_INITIAL_TEMP) : 0.0;
    }
    for (int a = 0; a < SB_N(s, SB_AHUS); a++) {
        const double* p = SB_D(s, SB_AHU_PARAMETERS) + a * SB_AHU_WIDTH;
        e->ahu[a] = (SbAhu){.temperature_setpoint = p[1],
            .pressure = p[2],
            .recirculation = p[0],
            .supply = p[1],
            .running = 1};
    }
    for (int z = 0; z < SB_N(s, SB_ZONES); z++) {
        const double* p = SB_D(s, SB_ZONE_PARAMETERS) + z * SB_ZONE_WIDTH;
        // VAV.reset preserves the last sensed thermostat window.
        e->zone[z].temperature = SB_P(s, SB_INITIAL_TEMP);
        e->zone[z].damper = p[3];
        e->zone[z].reheat = e->zone[z].flow = e->zone[z].conductance = 0;
    }
    e->water_running = 1;
    e->water_requests = 0;
    e->water_temperature = e->water_setpoint = SB_P(s, SB_WATER_SETPOINT);
    e->water_return = SB_P(s, SB_WATER_RETURN);
    e->pump_head = SB_P(s, SB_PUMP_HEAD);
    e->water_flow = e->tank_change = 0;
    // Like the reference reset, preserve the stochastic streams and occupants.
    sb_update_occupancy(e, -1, SB_I(s, SB_OCCUPANCY_ORDER));
    sb_observe(e);
}

static void sb_state_destroy(SbState* e) {
    SbScene* s = e->scene;
    pthread_mutex_lock(&sb_scene_mutex);
    if (--s->references == 0) {
        SbScene** link = &sb_scene_cache;
        while (*link != s) {
            link = &(*link)->next;
        }
        *link = s->next;
        munmap(s->mapping, s->bytes);
        free(s->solved_zone);
        free(s->path);
        free(s);
    }
    pthread_mutex_unlock(&sb_scene_mutex);
    free(e);
}

static SbState* sb_state_create(SbScene* s, uint32_t seed) {
    int n = SB_N(s, SB_SOLVED), z = SB_N(s, SB_ZONES), a = SB_N(s, SB_AHUS);
    int grid = SB_N(s, SB_GRID), observations = SB_N(s, SB_OBSERVATIONS), largest = 0;
    int people = SB_N(s, SB_OCCUPANTS);
    for (int j = 0; j < z; j++) {
        int count = SB_I(s, SB_ROOM_PTR)[j + 1] - SB_I(s, SB_ROOM_PTR)[j];
        if (count > largest) {
            largest = count;
        }
    }
    // Doubles and double-aligned structs precede pointers and the int/float/byte tail.
    size_t bytes = sizeof(SbState) +
        sizeof(double) * ((size_t)grid + 4 * (size_t)n + (size_t)z * z + 4 * z + a) +
        a * sizeof(SbAhu) + z * sizeof(SbZone) + z * sizeof(double*) +
        2 * largest * sizeof(int32_t) + observations * sizeof(float) + (size_t)z * people;
    SbState* e = (SbState*)calloc(1, bytes);
    assert(e);
    e->scene = s;
    e->temperature = (double*)(e + 1);
    e->mass = e->temperature + grid;
    e->uncoupled = e->mass + n;
    e->correction = e->uncoupled + n;
    e->solve_work = e->correction + n;
    e->dense = e->solve_work + n;
    e->power = e->dense + (size_t)z * z;
    e->zone_mean = e->power + z;
    e->zone_power = e->zone_mean + z;
    e->ahu_return = e->zone_power + z;
    e->occupancy = e->ahu_return + a;
    e->ahu = (SbAhu*)(e->occupancy + z);
    e->zone = (SbZone*)(e->ahu + a);
    e->dense_rows = (double**)(e->zone + z);
    e->swap_left = (int32_t*)(e->dense_rows + z);
    e->swap_right = e->swap_left + largest;
    e->observation = (float*)(e->swap_right + largest);
    e->occupants = (unsigned char*)(e->observation + observations);
    assert((char*)(e->occupants + (size_t)z * people) == (char*)e + bytes);
    for (int j = 0; j < z; j++) {
        e->zone[j].heating = SB_D(s, SB_ZONE_PARAMETERS)[j * SB_ZONE_WIDTH + 5];
        e->zone[j].cooling = SB_D(s, SB_ZONE_PARAMETERS)[j * SB_ZONE_WIDTH + 6];
    }
    sb_random_stream_init(
        &e->convection_rng, (const SbRandom*)s->array[SB_CONVECTION_RNG], seed, 0);
    sb_random_stream_init(
        &e->occupancy_rng, (const SbRandom*)s->array[SB_OCCUPANCY_RNG], seed, 0x9e3779b9u);
    e->occupancy_step = -2;
    sb_state_reset(e);
    return e;
}

static void sb_return_temperatures(SbState* e) {
    const SbScene* s = e->scene;
    const int32_t* ptr = SB_I(s, SB_ROOM_PTR);
    for (int a = 0; a < SB_N(s, SB_AHUS); a++) {
        double total = 0, area = 0;
        for (int z = 0; z < SB_N(s, SB_ZONES); z++) {
            if (SB_I(s, SB_ZONE_AHU)[z] == a) {
                int cells = ptr[z + 1] - ptr[z];
                total += e->zone_mean[z] * cells;
                area += cells;
            }
        }
        e->ahu_return[a] = area ? total / area : SB_P(s, SB_INITIAL_TEMP);
    }
}

// Packed reference actions: discrete[K+1], then continuous[3K+2+2V].
// Returns 0 during the episode, 1 at the reference Gym terminal, -1 on error.
static int sb_state_step(SbState* e, const float* action) {
    const SbScene* s = e->scene;
    int nz = SB_N(s, SB_ZONES), na = SB_N(s, SB_AHUS), n = SB_N(s, SB_SOLVED);
    if (e->step > SB_N(s, SB_STEPS)) {
        snprintf(e->error, sizeof(e->error), "Step after reference episode terminal; reset first");
        return -1;
    }
    for (int i = 0; i < SB_N(s, SB_ACTIONS); i++) {
        if (!isfinite(action[i]) ||
            (i < na + 1 ? (action[i] != 0 && action[i] != 1)
                        : (action[i] < -1.00001f || action[i] > 1.00001f))) {
            snprintf(e->error, sizeof(e->error), "Invalid hybrid action at slot %d", i);
            return -1;
        }
    }
    const SbField* fields = (const SbField*)s->array[SB_ACTION_FIELDS];
    for (int i = 0; i < SB_N(s, SB_ACTIONS); i++) {
        const SbField* f = fields + i;
        // Match NumPy float32 scalar arithmetic, followed by protobuf float32.
        float ratio = f->field == SB_ACT_RUN ? action[f->slot] : (action[f->slot] + 1.0f) / 2.0f;
        // NumPy rounds the product before adding the native minimum. Keep
        // that float32 boundary even when the host compiler contracts FMAs.
        volatile float scaled = ratio * (float)f->scale;
        float value = scaled + (float)f->mean;
        if (f->entity == SB_AHU_ENTITY) {
            SbAhu* a = e->ahu + f->index;
            switch (f->field) {
                case SB_ACT_RUN:
                    a->running = value == 1;
                    break;
                case SB_ACT_TEMP:
                    a->temperature_setpoint = value;
                    break;
                case SB_ACT_PRESSURE:
                    a->pressure = value;
                    break;
                case SB_ACT_RECIRCULATION:
                    a->recirculation = fmin(
                        fmax(value, 0), SB_D(s, SB_AHU_PARAMETERS)[f->index * SB_AHU_WIDTH + 6]);
                    break;
            }
        } else if (f->entity == SB_WATER_ENTITY) {
            switch (f->field) {
                case SB_ACT_RUN:
                    e->water_running = value == 1;
                    break;
                case SB_ACT_TEMP:
                    e->water_setpoint = value;
                    break;
                case SB_ACT_PRESSURE:
                    e->pump_head = value / 0.098;
                    break;
            }
        } else {
            SbZone* z = e->zone + f->index;
            if (f->field == SB_ACT_DAMPER) {
                z->damper = fmax(SB_D(s, SB_ZONE_PARAMETERS)[f->index * SB_ZONE_WIDTH + 3],
                    fmin(fmax(value, 0), 1));
            } else {
                z->reheat = fmin(fmax(value, 0), 1);
            }
        }
    }
    if (SB_P(s, SB_HEATING_RATE) <= 0 || SB_P(s, SB_COOLING_RATE) <= 0) {
        e->water_temperature = e->water_setpoint;
    }
    const double* clock = sb_clock(e, e->step);
    const int32_t *room_ptr = SB_I(s, SB_ROOM_PTR), *zone_ahu = SB_I(s, SB_ZONE_AHU);
    sb_update_occupancy(e, e->step, SB_I(s, SB_ROOM_ORDER));
    sb_zone_means(e);
    sb_return_temperatures(e);
    double factors = 0;
    for (int a = 0; a < na; a++) {
        SbAhu* h = e->ahu + a;
        double mixed = h->recirculation * e->ahu_return[a] + (1.0 - h->recirculation) * clock[0];
        h->supply = h->running ? fmin(mixed, h->temperature_setpoint) : mixed;
        h->flow = 0;
        h->requests = 0;
    }
    for (int z = 0; z < nz; z++) {
        SbZone* v = e->zone + z;
        const double* p = SB_D(s, SB_ZONE_PARAMETERS) + z * SB_ZONE_WIDTH;
        v->temperature = e->zone_mean[z];
        v->heating = clock[1];
        v->cooling = clock[2];
        v->flow = fmax(v->damper * p[0] * sqrt(sb_pressure(e, zone_ahu[z]) / p[2]), 0.00001);
        e->ahu[zone_ahu[z]].flow += v->flow;
        factors += v->reheat * p[1];
    }
    double pressure = sb_water_pressure(e);
    e->water_flow = factors *
        sqrt(pressure / (1.0 + factors * factors * SB_P(s, SB_HEADER_RESISTANCE))) / 3600.0;
    e->water_requests = nz;
    double total_reheat = 0, lowest_supply = INFINITY, highest_supply = -INFINITY;
    for (int z = 0; z < nz; z++) {
        SbZone* v = e->zone + z;
        const double* p = SB_D(s, SB_ZONE_PARAMETERS) + z * SB_ZONE_WIDTH;
        SbAhu* a = e->ahu + zone_ahu[z];
        double max_flow = SB_D(s, SB_AHU_PARAMETERS)[zone_ahu[z] * SB_AHU_WIDTH + 4];
        double ratio = a->flow > 0 ? fmin(1.0, max_flow / a->flow) : 1.0;
        v->flow *= ratio;
        v->conductance = v->flow * SB_AIR_CAPACITY;
        double water_flow = factors ? e->water_flow * (v->reheat * p[1] / factors) : 0;
        double effectiveness =
            v->conductance > 0 ? fmin(1.0, water_flow * SB_WATER_CAPACITY / v->conductance) : 0;
        double gap = e->water_temperature - a->supply;
        if (gap > 0) {
            effectiveness = fmin(effectiveness, fmax(0, p[4] - a->supply) / gap);
        }
        double coil = effectiveness * v->conductance * gap;
        total_reheat += coil;
        lowest_supply = fmin(lowest_supply, a->supply);
        highest_supply = fmax(highest_supply, a->supply);
        int cells = room_ptr[z + 1] - room_ptr[z];
        double fixed_power = coil +
            SB_P(s, SB_INTERNAL_GAIN) * SB_P(s, SB_CV_AREA) * clock[7] * cells +
            e->occupancy[z] * SB_P(s, SB_OCCUPANT_HEAT);
        e->zone_power[z] = fixed_power / cells;
    }
    // Replace unrestricted demand with capped delivered flow, as the plant does.
    for (int a = 0; a < na; a++) {
        e->ahu[a].flow = 0;
        e->ahu[a].requests = 0;
    }
    for (int z = 0; z < nz; z++) {
        SbAhu* a = e->ahu + zone_ahu[z];
        if (e->zone[z].flow > 0) {
            a->flow = fmin(a->flow + e->zone[z].flow,
                SB_D(s, SB_AHU_PARAMETERS)[zone_ahu[z] * SB_AHU_WIDTH + 4]);
            a->requests++;
        }
    }
    const int32_t* solved = SB_I(s, SB_SOLVED_INDEX);
    for (int i = 0; i < n; i++) {
        int z = s->solved_zone[i];
        e->uncoupled[i] = SB_D(s, SB_CAPACITY)[i] * e->temperature[solved[i]] +
            (z >= 0 ? e->zone_power[z] : 0.0) + clock[0] * SB_D(s, SB_EXPOSURE)[i] +
            SB_D(s, SB_MASS_COUPLING)[i] * e->mass[i];
    }
    sb_lu_solve(s, e->uncoupled, e->solve_work);
    const int32_t *sp = SB_I(s, SB_SENSED_PTR), *si = SB_I(s, SB_SENSED_INDEX);
    const double *sv = SB_D(s, SB_SENSED_VALUE), *response = SB_D(s, SB_RESPONSE);
    for (int z = 0; z < nz; z++) {
        double sensed = 0, g = e->zone[z].conductance;
        for (int j = sp[z]; j < sp[z + 1]; j++) {
            sensed += sv[j] * e->uncoupled[si[j]];
        }
        e->power[z] = g * (e->ahu[zone_ahu[z]].supply - sensed);
        for (int j = 0; j < nz; j++) {
            e->dense[(size_t)z * nz + j] = g * response[(size_t)z * nz + j] + (j == z);
        }
    }
    for (int i = 0; i < nz; i++) {
        e->dense_rows[i] = e->dense + (size_t)i * nz;
    }
    for (int k = 0; k < nz; k++) {
        int pivot = k;
        for (int i = k + 1; i < nz; i++) {
            if (fabs(e->dense_rows[i][k]) > fabs(e->dense_rows[pivot][k])) {
                pivot = i;
            }
        }
        assert(e->dense_rows[pivot][k] != 0.0);
        if (pivot != k) {
            double* row = e->dense_rows[k];
            e->dense_rows[k] = e->dense_rows[pivot];
            e->dense_rows[pivot] = row;
            double rhs = e->power[k];
            e->power[k] = e->power[pivot];
            e->power[pivot] = rhs;
        }
        for (int i = k + 1; i < nz; i++) {
            double factor = e->dense_rows[i][k] / e->dense_rows[k][k];
            if (factor == 0.0) {
                continue;
            }
            for (int j = k + 1; j < nz; j++) {
                e->dense_rows[i][j] -= factor * e->dense_rows[k][j];
            }
            e->power[i] -= factor * e->power[k];
        }
    }
    for (int i = nz - 1; i >= 0; i--) {
        double rhs = e->power[i];
        for (int j = i + 1; j < nz; j++) {
            rhs -= e->dense_rows[i][j] * e->power[j];
        }
        e->power[i] = rhs / e->dense_rows[i][i];
    }
    memset(e->correction, 0, (size_t)n * sizeof(double));
    const int32_t *pp = SB_I(s, SB_APPLIED_PTR), *pi = SB_I(s, SB_APPLIED_INDEX);
    const double* pv = SB_D(s, SB_APPLIED_VALUE);
    for (int z = 0; z < nz; z++) {
        for (int j = pp[z]; j < pp[z + 1]; j++) {
            e->correction[pi[j]] += pv[j] * e->power[z];
        }
    }
    sb_lu_solve(s, e->correction, e->solve_work);
    int k = 0, diverged = clock[0] < 150 || clock[0] > 500;
    for (int i = 0; i < SB_N(s, SB_GRID); i++) {
        if (k < n && solved[k] == i) {
            double t = e->uncoupled[k] + e->correction[k];
            assert(isfinite(t));
            diverged |= t < 150 || t > 500;
            e->temperature[i] = t;
            e->mass[k] = e->mass[k] * SB_D(s, SB_MASS_RETAINED)[k] + SB_D(s, SB_MASS_GAINED)[k] * t;
            k++;
        } else {
            e->temperature[i] = clock[0];
        }
    }
    double p = SB_P(s, SB_CONVECTION_PROBABILITY);
    if (p != 0.0) {
        const int32_t *rooms = SB_I(s, SB_ROOM_PTR), *cv = SB_I(s, SB_ROOM_INDEX);
        const int32_t *ptr = SB_I(s, SB_CANDIDATE_PTR), *candidate = SB_I(s, SB_CANDIDATE_INDEX);
        for (int r = 0; r < SB_N(s, SB_ZONES); r++) {
            int z = SB_I(s, SB_ROOM_ORDER)[r], count = 0;
            for (int i = rooms[z]; i < rooms[z + 1]; i++) {
                if (sb_random_double(&e->convection_rng) > p) {
                    continue;
                }
                int n = ptr[i + 1] - ptr[i];
                if (!n) {
                    continue;
                }
                e->swap_left[count] = i;
                e->swap_right[count++] = candidate[ptr[i] + sb_random_below(&e->convection_rng, n)];
            }
            for (int i = count - 1; i > 0; i--) {
                int j = sb_random_below(&e->convection_rng, i + 1);
                int a = e->swap_left[i];
                e->swap_left[i] = e->swap_left[j];
                e->swap_left[j] = a;
                a = e->swap_right[i];
                e->swap_right[i] = e->swap_right[j];
                e->swap_right[j] = a;
            }
            for (int k = 0; k < count; k++) {
                int a = cv[e->swap_left[k]], b = cv[e->swap_right[k]];
                double held = e->temperature[a];
                e->temperature[a] = e->temperature[b];
                e->temperature[b] = held;
            }
        }
    }
    if (diverged) {
        // Preserve the reference's divergence warning and post-convection
        // clipping. Its interior mass has already advanced with the raw solve.
        fprintf(stderr,
            "Smart Buildings: temperature field left [150, 500] K at step %d; finite-difference "
            "solve diverged\\n",
            e->step);
        for (int i = 0; i < SB_N(s, SB_GRID); i++) {
            e->temperature[i] = fmax(150, fmin(500, e->temperature[i]));
        }
    }
    if (e->water_flow > 0) {
        double value = e->water_temperature - total_reheat / (SB_WATER_CAPACITY * e->water_flow);
        double air = total_reheat >= 0 ? lowest_supply : highest_supply;
        e->water_return =
            fmin(fmax(e->water_temperature, air), fmax(fmin(e->water_temperature, air), value));
    }
    e->step++;
    // The reference reads the boiler sensor after advancing time, before reward.
    double old_water = e->water_temperature;
    if (SB_P(s, SB_HEATING_RATE) > 0 && SB_P(s, SB_COOLING_RATE) > 0) {
        if (e->water_setpoint > old_water) {
            e->water_temperature = fmin(
                e->water_setpoint, old_water + SB_P(s, SB_HEATING_RATE) * SB_P(s, SB_DT) / 60.0);
        } else {
            e->water_temperature = fmax(
                e->water_setpoint, old_water - SB_P(s, SB_COOLING_RATE) * SB_P(s, SB_DT) / 60.0);
        }
    } else {
        e->water_temperature = e->water_setpoint;
    }
    e->tank_change = e->water_temperature - old_water;
    sb_observe(e); // Occupancy observation refers to the interval that just ended.
    sb_update_occupancy(e, e->step, SB_I(s, SB_ROOM_ORDER)); // Reward refers to the next interval.
    clock = sb_clock(e, e->step);
    sb_zone_means(e);
    sb_return_temperatures(e);
    double loss = 0, occupancy = 0;
    for (int z = 0; z < SB_N(s, SB_ZONES); z++) {
        double temp = (float)e->zone_mean[z], low = (float)clock[1], high = (float)clock[2];
        double deviation = fmax(0.0, fmax(temp - high, low - temp));
        double w = SB_P(s, SB_DEVIATION_REFERENCE), d = (deviation - w) / w;
        double shortfall = deviation <= w ? deviation / w : 1.0 + d * d;
        loss += shortfall * e->occupancy[z];
        occupancy += e->occupancy[z];
    }
    e->comfort_loss = occupancy ? loss / occupancy * SB_P(s, SB_PRODUCTIVITY_RATIO) : 0.0;
    double intake = 0, exhaust = 0, cooling = 0;
    for (int a = 0; a < SB_N(s, SB_AHUS); a++) {
        const SbAhu* h = e->ahu + a;
        const double* ap = SB_D(s, SB_AHU_PARAMETERS) + a * SB_AHU_WIDTH;
        double flow = h->running ? h->flow : 0.0, fan_pressure = sb_pressure(e, a);
        intake += flow * fan_pressure / ap[3];
        exhaust += flow * (1.0 - h->recirculation) * fan_pressure / ap[3];
        double mixed = h->recirculation * e->ahu_return[a] + (1.0 - h->recirculation) * clock[0];
        double supply = h->running ? fmin(mixed, h->temperature_setpoint) : mixed;
        cooling += h->flow * SB_AIR_CAPACITY * (supply - mixed) / ap[7];
    }
    double pump = e->water_flow * 1000.0 * 9.8 * (e->water_running ? e->pump_head : 0.0) /
        SB_P(s, SB_PUMP_EFFICIENCY);
    double electricity =
        (double)(float)(intake + exhaust) + fabs((double)(float)cooling) + (double)(float)pump;
    double water_temp = fmax(e->water_setpoint, e->water_return);
    double dissipation = fmax(0.0, water_temp - clock[0]) * SB_P(s, SB_TANK_CONDUCTANCE);
    double gas = fmax(0.0,
        SB_WATER_CAPACITY * e->water_flow * (water_temp - e->water_return) + dissipation +
            SB_WATER_CAPACITY * SB_P(s, SB_TANK_CAPACITY) * e->tank_change / SB_P(s, SB_DT));
    gas = (float)gas;
    e->energy_loss = electricity * clock[8] + gas * clock[9];
    e->carbon_loss = electricity * clock[10] + gas * clock[11];
    double cw = SB_P(s, SB_COMFORT_WEIGHT), ew = SB_P(s, SB_ENERGY_WEIGHT),
           bw = SB_P(s, SB_CARBON_WEIGHT);
    e->reward = (float)(-(cw * e->comfort_loss + ew * e->energy_loss + bw * e->carbon_loss) /
        (cw + ew + bw));
    e->episode_return += e->reward;
    return e->step > SB_N(s, SB_STEPS);
}

#endif

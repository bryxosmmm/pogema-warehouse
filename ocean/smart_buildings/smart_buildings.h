// SPDX-License-Identifier: Apache-2.0
// Derived from the Google Smart Buildings Simulator and the 2026 starter kit.
#ifndef PUFFER_SMART_BUILDINGS_H
#define PUFFER_SMART_BUILDINGS_H

#include <glob.h>
#include <limits.h>
#include <sys/stat.h>
#include "core.h"
typedef float obs_t;
#include "pufferenv.h"
// Export assets first. Limits come from those assets, not arbitrary truncation.
#include "../../resources/smart_buildings/layout.h"

#define SB_ZONE_FEATURES 8
#define SB_AHU_FEATURES 16
#define SB_AHU_OBS_OFFSET (SB_MAX_ZONES * SB_ZONE_FEATURES)
#define SB_WATER_OBS_OFFSET (SB_AHU_OBS_OFFSET + SB_MAX_AHUS * SB_AHU_FEATURES)
#define SB_AUX_OBS_OFFSET (SB_WATER_OBS_OFFSET + 7)
#define OBS_SIZE (SB_AUX_OBS_OFFSET + SB_MAX_AUX)
#define SB_RUN_CONTROLS (SB_MAX_AHUS + 1)
#define SB_HVAC_CONTROLS (3 * SB_MAX_AHUS + 2 + 2 * SB_MAX_ZONES)
#define NUM_ATNS (SB_RUN_CONTROLS + SB_HVAC_CONTROLS)
#define PUF_STEPS_PER_SEC 10

struct Log {
    float perf, score, episode_return, episode_length;
    float comfort_regret, energy_regret, carbon_regret;
    float n;
};

struct Env {
    Log log;
    Agent agents[1];
    int tag, boundary_reached, num_agents;
    unsigned int rng;
    SbState* building;
    Texture2D texture;
    Color* pixels;
    int owns_window;
    int episode_steps;
    int observation_index[OBS_SIZE];
    int action_index[NUM_ATNS];
    float native_actions[NUM_ATNS];
    unsigned char mask[NUM_ATNS];
    double comfort_sum, energy_sum, carbon_sum;
};

static void sb_ocean_observe(Env* env) {
    const SbScene* s = env->building->scene;
    float* obs = env->agents[0].observations;
    for (int i = 0; i < SB_N(s, SB_OBSERVATIONS); i++) {
        obs[env->observation_index[i]] = env->building->observation[i];
    }
}

void puf_init(Env* env, Dict* kwargs) {
    const char* path = dict_get_str(kwargs, "scene_path");
    assert(path && path[0]);
    char pattern[PATH_MAX];
    struct stat status;
    int length = snprintf(pattern, sizeof(pattern), "%s%s", path,
        stat(path, &status) == 0 && S_ISDIR(status.st_mode) ? "/*.puf" : "");
    assert(length >= 0 && length < (int)sizeof(pattern));
    glob_t files = {0};
    int result = glob(pattern, 0, NULL, &files);
    assert(result == 0 && files.gl_pathc);
    SbScene* scene = sb_scene_acquire(files.gl_pathv[env->rng % files.gl_pathc]);
    globfree(&files);
    assert(SB_N(scene, SB_ZONES) <= SB_MAX_ZONES && SB_N(scene, SB_AHUS) <= SB_MAX_AHUS &&
        SB_N(scene, SB_AUX) <= SB_MAX_AUX && SB_N(scene, SB_OBSERVATIONS) <= OBS_SIZE);
    env->building = sb_state_create(scene, env->rng);
    DictItem* horizon = dict_find(kwargs, "episode_steps");
    env->episode_steps = horizon ? (int)horizon->value : SB_N(scene, SB_STEPS) + 1;
    assert(env->episode_steps > 0 && env->episode_steps <= SB_N(scene, SB_STEPS) + 1);
    int offsets[] = {0, SB_AHU_OBS_OFFSET, SB_WATER_OBS_OFFSET, SB_AUX_OBS_OFFSET};
    int strides[] = {SB_ZONE_FEATURES, SB_AHU_FEATURES, 0, 0};
    const SbField* observations = (const SbField*)scene->array[SB_OBSERVATION_FIELDS];
    for (int i = 0; i < SB_N(scene, SB_OBSERVATIONS); i++) {
        const SbField* f = observations + i;
        int index = offsets[f->entity] + f->index * strides[f->entity] + f->field;
        assert(index >= 0 && index < OBS_SIZE);
        env->observation_index[i] = index;
    }
    memset(env->mask, 0, sizeof(env->mask));
    const SbField* actions = (const SbField*)scene->array[SB_ACTION_FIELDS];
    for (int i = 0; i < SB_N(scene, SB_ACTIONS); i++) {
        const SbField* f = actions + i;
        int index;
        if (f->entity == SB_AHU_ENTITY) {
            index = f->field == SB_ACT_RUN
                ? f->index
                : SB_RUN_CONTROLS + 3 * f->index + f->field - SB_ACT_TEMP;
        } else if (f->entity == SB_WATER_ENTITY) {
            index = f->field == SB_ACT_RUN
                ? SB_MAX_AHUS
                : SB_RUN_CONTROLS + 3 * SB_MAX_AHUS + f->field - SB_ACT_TEMP;
        } else {
            index =
                SB_RUN_CONTROLS + 3 * SB_MAX_AHUS + 2 + 2 * f->index + f->field - SB_ACT_DAMPER;
        }
        assert(index >= 0 && index < NUM_ATNS);
        env->action_index[f->slot] = index;
        env->mask[index] = 1;
    }
    env->num_agents = 1;
    env->agents[0].policy = 0;
    env->agents[0].action_mask = NULL;
}

void puf_reset(Env* env) {
    sb_state_reset(env->building);
    env->comfort_sum = env->energy_sum = env->carbon_sum = 0;
    env->boundary_reached = 0;
    Agent* a = env->agents;
    if (!a->action_mask) {
        a->action_mask = env->mask;
    } else if (a->action_mask != env->mask) {
        memcpy(a->action_mask, env->mask, sizeof(env->mask));
    }
    memset(a->observations, 0, OBS_SIZE * sizeof(obs_t));
    const SbScene* s = env->building->scene;
    for (int z = 0; z < SB_N(s, SB_ZONES); z++) {
        a->observations[z * SB_ZONE_FEATURES + 6] = 1;
        a->observations[z * SB_ZONE_FEATURES + 7] = (float)SB_I(s, SB_ZONE_AHU)[z];
    }
    for (int i = 0; i < SB_N(s, SB_AHUS); i++) {
        a->observations[SB_AHU_OBS_OFFSET + i * SB_AHU_FEATURES + 15] = 1;
    }
    a->rewards[0] = a->terminals[0] = 0;
    sb_ocean_observe(env);
}

void puf_step(Env* env) {
    Agent* a = env->agents;
    SbState* b = env->building;
    int run_controls = SB_N(b->scene, SB_AHUS) + 1;
    for (int i = 0; i < SB_N(b->scene, SB_ACTIONS); i++) {
        float value = a->actions[env->action_index[i]];
        assert(isfinite(value));
        // Match WEF: score the sampled Gaussian latent, decode binary effects here.
        env->native_actions[i] = i < run_controls ? (float)(value > 0.0f)
            : fmaxf(-1.0f, fminf(1.0f, value));
    }
    int done = sb_state_step(b, env->native_actions);
    assert(done >= 0);
    float reward = (float)b->reward;
    env->comfort_sum += b->comfort_loss;
    env->energy_sum += b->energy_loss;
    env->carbon_sum += b->carbon_loss;
    done = done || b->step >= env->episode_steps;
    if (done) {
        env->log.perf += (float)(1.0 + b->episode_return / b->step);
        env->log.score += (float)b->episode_return;
        env->log.episode_return += (float)b->episode_return;
        env->log.episode_length += (float)b->step;
        env->log.comfort_regret += (float)(env->comfort_sum / b->step);
        env->log.energy_regret += (float)(env->energy_sum / b->step);
        env->log.carbon_regret += (float)(env->carbon_sum / b->step);
        env->log.n += 1;
        puf_reset(env);
        env->boundary_reached = 1;
    } else {
        env->boundary_reached = 0;
        sb_ocean_observe(env);
    }
    a->rewards[0] = reward;
    a->terminals[0] = (float)done;
}

void puf_log(Log* log, Dict* out) {
    dict_set(out, "perf", log->perf);
    dict_set(out, "score", log->score);
    dict_set(out, "episode_return", log->episode_return);
    dict_set(out, "episode_length", log->episode_length);
    dict_set(out, "comfort_regret", log->comfort_regret);
    dict_set(out, "energy_regret", log->energy_regret);
    dict_set(out, "carbon_regret", log->carbon_regret);
    dict_set(out, "n", log->n);
}

void puf_render(Env* env) {
    SbState* b = env->building;
    const SbScene* s = b->scene;
    int rows = SB_N(s, SB_ROWS), cols = SB_N(s, SB_COLS);
    if (!env->pixels) {
        if (!IsWindowReady()) {
            SetConfigFlags(FLAG_WINDOW_RESIZABLE);
            InitWindow(1080, 720, "PufferLib Smart Buildings");
            SetTargetFPS(60);
            env->owns_window = 1;
        }
        env->pixels = (Color*)malloc((size_t)rows * cols * sizeof(Color));
        assert(env->pixels);
    }
    if (IsKeyDown(KEY_LEFT_SHIFT) && IsKeyPressed(KEY_SPACE)) {
        float running = env->agents[0].actions[0] > 0 ? -1.0f : 1.0f;
        for (int i = 0; i < SB_N(s, SB_AHUS); i++) {
            env->agents[0].actions[i] = running;
        }
        env->agents[0].actions[SB_MAX_AHUS] = running;
    }
    if (IsKeyDown(KEY_LEFT_SHIFT) && IsKeyPressed(KEY_R)) {
        puf_reset(env);
    }
    for (int i = 0; i < SB_N(s, SB_GRID); i++) {
        float t = (float)fmax(0.0, fmin(1.0, (b->temperature[i] - 288.15) / 20.0));
        env->pixels[i] = (Color){(unsigned char)(255 * t),
            (unsigned char)(160 * (1 - fabsf(2 * t - 1))), (unsigned char)(255 * (1 - t)), 255};
    }
    if (!env->texture.id) {
        Image image = {env->pixels, cols, rows, 1, PIXELFORMAT_UNCOMPRESSED_R8G8B8A8};
        env->texture = LoadTextureFromImage(image);
        SetTextureFilter(env->texture, TEXTURE_FILTER_POINT);
    } else {
        UpdateTexture(env->texture, env->pixels);
    }
    float available_width = fmaxf(1, (float)GetScreenWidth() - 32);
    float available_height = fmaxf(1, (float)GetScreenHeight() - 112);
    float scale = fminf(available_width / cols, available_height / rows);
    Rectangle destination = {
        16 + (available_width - cols * scale) / 2, 72, cols * scale, rows * scale};
    BeginDrawing();
    ClearBackground((Color){12, 18, 24, 255});
    const char* name = strrchr(s->path, '/');
    DrawText(name ? name + 1 : s->path, 16, 12, 20, RAYWHITE);
    char label[256];
    snprintf(label, sizeof(label), "Step %d/%d   Outside %.1f C   Reward %.5f   %d zones / %d AHUs",
        b->step, env->episode_steps, sb_clock(b, b->step)[0] - 273.15, b->reward, SB_N(s, SB_ZONES),
        SB_N(s, SB_AHUS));
    DrawText(label, 16, 40, 18, LIGHTGRAY);
    DrawTexturePro(env->texture, (Rectangle){0, 0, (float)cols, (float)rows}, destination,
        (Vector2){0, 0}, 0, WHITE);
    DrawText("Temperature: blue 15 C / red 35 C     Shift+Space: toggle plant     Shift+R: reset",
        16, GetScreenHeight() - 26, 16, LIGHTGRAY);
    EndDrawing();
    puf_web_vsync();
}

void puf_close(Env* env) {
    if (env->pixels) {
        UnloadTexture(env->texture);
        free(env->pixels);
        if (env->owns_window) {
            CloseWindow();
        }
    }
    sb_state_destroy(env->building);
    env->building = NULL;
}

#endif

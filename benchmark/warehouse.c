#define PUFFERCPU_EVAL_MAIN
#define ENV_HEADER "ocean/pogema/pogema.h"
#define PUFFER_ENV_NAME "pogema"
#define POGEMA_MAX_AGENTS 5000
#define main puffer_viewer_main
#include "src/puffercpu.c"
#undef main
#include <unistd.h>

#define DATA "build/warehouse-benchmark/"

typedef struct {
    const char* name;
    int fleets[3];
} Layout;

const Layout layouts[] = {
    {"rhcr-fulfillment", {60, 100, 140}},
    {"rhcr-sortation", {200, 600, 1000}},
    {"home-conventional", {40, 88}},
    {"home-optimized", {40, 88}},
    {"station-conventional", {100, 200}},
    {"station-optimized", {100, 200}},
    {"warehouse_large", {1000, 2000, 3000}},
    {"sortation_large", {1200, 2400, 5000}},
};

typedef struct {
    int* ends;
    int* stations;
    int* nearest;
    int* tasks;
    int num_ends, num_stations, num_tasks;
    int fleet;
} Workload;

int padded(Env* env, int cell) {
    assert(cell >= 0 && cell < env->height * env->width);
    int y = cell / env->width + POGEMA_RADIUS;
    int x = cell % env->width + POGEMA_RADIUS;
    return y * env->stride + x;
}

unsigned sample(unsigned* state, unsigned count) {
    unsigned value;
    do {
        *state += 0x9e3779b9U;
        value = *state;
        value = (value ^ (value >> 16)) * 0x85ebca6bU;
        value = (value ^ (value >> 13)) * 0xc2b2ae35U;
        value ^= value >> 16;
    } while (value < -count % count);
    return value % count;
}

int next_goal(Workload* work, unsigned* rng, int agent, int prev, int* cursor) {
    int goal;
    if (work->tasks) {
        do {
            goal = work->tasks[*cursor];
            *cursor = (*cursor + work->fleet) % work->num_tasks;
        } while (goal == prev);
        return goal;
    }
    if (work->nearest && *cursor % 2 == (agent % 2)) {
        goal = work->nearest[prev];
        if (goal != prev) {
            ++*cursor;
            return goal;
        }
        ++*cursor;
    }
    int* pool = work->stations && !work->nearest && *cursor % 2 ?
        work->stations : work->ends;
    int count = pool == work->stations ? work->num_stations : work->num_ends;
    assert(count > 1);
    do {
        goal = pool[sample(rng, count)];
    } while (goal == prev);
    ++*cursor;
    return goal;
}

void run_group(int layout, int n, int instances, int ticks, Weights* weights,
        int hidden, int layers, FILE* state, FILE* action) {
    const char* name = layouts[layout].name;
    char path[256], value[32];
    Ini ini = {0};
    puf_ini_load_env(&ini, "pogema", 0, NULL);
    Dict* cfg = puf_ini_section(&ini, "env", 0);
    snprintf(path, sizeof(path), DATA "%s.map", name);
    puf_ini_set(cfg, "map_path", path);
    puf_ini_set(cfg, "map_generator", "random");
    puf_ini_set(cfg, "on_target", "restart");
    puf_ini_set(cfg, "collision_system", "soft");
    puf_ini_set(cfg, "empty_outside", "1");
    snprintf(value, sizeof(value), "%d", n);
    puf_ini_set(cfg, "num_agents", value);
    snprintf(value, sizeof(value), "%d", ticks);
    puf_ini_set(cfg, "max_episode_steps", value);
    Env* env = calloc(1, sizeof(Env));
    puf_init(env, cfg);
    puf_ini_free(&ini);

    int area = env->width * env->height;
    int* starts = malloc(area * sizeof(int));
    int* ends = malloc(area * sizeof(int));
    int* stations = malloc(area * sizeof(int));
    unsigned char* lanes = calloc(env->cells, 1);
    snprintf(path, sizeof(path), DATA "%s.grid", name);
    FILE* f = fopen(path, "r");
    int height, width, directed;
    assert(f && fscanf(f, "%d%d%d", &height, &width, &directed) == 3);
    assert(height == env->height && width == env->width && directed == (layout == 1));
    int num_starts = 0, num_ends = 0, num_stations = 0;
    for (int j = 0; j < area; j++) {
        char tile;
        assert(fscanf(f, " %c", &tile) == 1);
        int p = padded(env, j);
        assert((tile == '#') == env->base_map[p]);
        if (tile == 'r' || ((layout == 1 || layout >= 4) && tile != '#')) {
            starts[num_starts++] = p;
        }
        if (tile == 'e') {
            ends[num_ends++] = p;
        }
        if (tile == 'w') {
            stations[num_stations++] = p;
        }
    }
    int moves[] = {0, -env->stride, env->stride, -1, 1};
    int* nearest = NULL;
    if (directed) {
        for (int j = 0; j < area; j++) {
            unsigned mask;
            assert(fscanf(f, "%1x", &mask) == 1);
            lanes[padded(env, j)] = mask;
        }
        nearest = malloc(env->cells * sizeof(int));
        int* queue = env->queue;
        for (int p = 0; p < env->cells; p++) {
            nearest[p] = -1;
        }
        for (int i = 0; i < num_stations; i++) {
            queue[i] = stations[i];
            nearest[stations[i]] = stations[i];
        }
        int tail = num_stations;
        for (int i = 0; i < tail; i++) {
            int p = queue[i];
            for (int a = 1; a < 5; a++) {
                int q = p - moves[a];
                if (nearest[q] < 0 && (lanes[q] & (1 << (a - 1)))) {
                    nearest[q] = nearest[p];
                    queue[tail++] = q;
                }
            }
        }
        for (int i = 0; i < num_starts; i++) {
            assert(nearest[starts[i]] >= 0);
        }
    }
    fclose(f);

    Workload work = {.ends = ends, .stations = num_stations ? stations : NULL,
        .nearest = nearest, .num_ends = num_ends, .num_stations = num_stations, .fleet = n};
    if (layout >= 6) {
        snprintf(path, sizeof(path), DATA "%s-%d.starts", name, n);
        f = fopen(path, "r");
        assert(f && fscanf(f, "%d", &num_starts) == 1 && num_starts == n);
        for (int a = 0; a < n; a++) {
            int cell;
            assert(fscanf(f, "%d", &cell) == 1);
            starts[a] = padded(env, cell);
        }
        fclose(f);
        snprintf(path, sizeof(path), DATA "%s.tasks", name);
        f = fopen(path, "r");
        assert(f && fscanf(f, "%d", &work.num_tasks) == 1 && work.num_tasks > n);
        // Complete round-robin rows keep each agent on its own demand stream.
        work.num_tasks -= work.num_tasks % n;
        work.tasks = malloc(work.num_tasks * sizeof(int));
        for (int i = 0; i < work.num_tasks; i++) {
            int cell;
            assert(fscanf(f, "%d", &cell) == 1);
            work.tasks[i] = padded(env, cell);
            assert(!env->base_map[work.tasks[i]]);
        }
        assert(work.num_tasks >= 2 * n);
        for (int a = 0; a < n; a++) {
            int j = a + n;
            while (j < work.num_tasks && work.tasks[j] == work.tasks[a]) {
                j += n;
            }
            assert(j < work.num_tasks);
        }
        fclose(f);
    }
    assert(num_starts >= n);
    for (int i = 0; i < num_starts; i++) {
        assert(!env->base_map[starts[i]]);
    }

    int* pool = malloc(num_starts * sizeof(int));
    int* cursor = malloc(n * sizeof(int));
    int* assigned = malloc(n * sizeof(int));
    unsigned* rng = malloc(n * sizeof(unsigned));
    env->goals = malloc(2 * n * sizeof(int));
    env->fixed_starts = n;
    env->has_goal_sequences = 1;
    float* obs = calloc((size_t)n * OBS_SIZE, sizeof(float));
    float* buffers = calloc(3 * n, sizeof(float));
    float* acts = buffers;
    float* terminal = buffers + 2 * n;
    for (int a = 0; a < n; a++) {
        env->goal_begin[a] = 2 * a;
        env->agents[a].observations = obs + (size_t)a * OBS_SIZE;
        env->agents[a].actions = acts + a;
        env->agents[a].rewards = buffers + n + a;
        env->agents[a].terminals = terminal + a;
    }
    env->goal_begin[n] = 2 * n;
    int sizes[] = ACT_SIZES;
    PufferNet* net = NULL;
    if (weights) {
        weights->idx = 0;
        assert(weights->size - 7 == puffernet_weight_count(OBS_SIZE, hidden, layers, sizes, 1));
        net = make_puffernet(weights, n, OBS_SIZE, hidden, layers, sizes, 1);
    }
    unsigned char* mask = directed ? malloc(5 * n) : NULL;
    unsigned char* reply = action ? malloc(n) : NULL;
    for (int seed = 0; seed < instances; seed++) {
        srand(seed);
        unsigned start_rng = seed;
        memcpy(pool, starts, num_starts * sizeof(int));
        for (int a = 0; a < n; a++) {
            if (!work.tasks) {
                int j = a + sample(&start_rng, num_starts - a);
                int tmp = pool[j];
                pool[j] = pool[a];
                pool[a] = tmp;
            }
            env->fixed_start[a] = pool[a];
            rng[a] = (seed + 1U) * 2654435761U ^ (a + 1U) * 2246822519U;
            cursor[a] = work.tasks ? (seed * (work.num_tasks / n) / 10) * n + a : 0;
            int first = next_goal(&work, rng + a, a, pool[a], cursor + a);
            env->goals[2*a] = first;
            env->goals[2*a + 1] = next_goal(&work, rng + a, a, first, cursor + a);
            terminal[a] = 1;
            assigned[a] = 0;
        }
        puf_reset(env);
        int64_t overdue = 0;
        while (!env->boundary_reached) {
            if (mask) {
                for (int a = 0; a < n; a++) {
                    unsigned lane = lanes[env->pos[a]];
                    mask[5 * a] = 1;
                    for (int move = 1; move < 5; move++) {
                        mask[5 * a + move] = (lane >> (move - 1)) & 1;
                    }
                }
            }
            if (net) {
                forward_puffernet(net, obs, acts, mask, terminal);
            }
            if (action) {
                int header[] = {n, env->tick, seed, POGEMA_RADIUS};
                assert(fwrite(header, sizeof(int), 4, state) == 4);
                assert(fwrite(env->pos, sizeof(int), n, state) == n);
                assert(fwrite(env->goal, sizeof(int), n, state) == n);
                assert(fflush(state) == 0 && fread(reply, 1, n, action) == n);
                for (int a = 0; a < n; a++) {
                    assert(reply[a] < 5);
                    acts[a] = !mask || mask[5 * a + reply[a]] ? reply[a] : 0;
                }
            }
            if (mask) {
                for (int a = 0; a < n; a++) {
                    assert(mask[5 * a + (int)acts[a]]);
                }
            }
            pogema_step(env);
            for (int a = 0; a < n; a++) {
                overdue += env->tick - assigned[a] > 256;
                if (env->was_on_goal[a]) {
                    assigned[a] = env->tick;
                    int slot = 2 * a + (env->goal_index[a] ^ 1);
                    env->goals[slot] = next_goal(&work, rng + a, a, env->goal[a], cursor + a);
                }
            }
        }
        printf("%s,%d,%d,%d,%d,%.8f,%.8f,%.8f\n",
            layout == 0 && n == 192 ? "rhcr-fulfillment-192" : name, n, seed, env->tick,
            env->deliveries, env->log.throughput, env->log.throughput_p10_32,
            (double)overdue / ((int64_t)n * env->tick));
        fflush(stdout);
        memset(&env->log, 0, sizeof(env->log));
    }
    free(mask);
    free(reply);
    if (net) {
        free_puffernet(net);
    }
    free(env->goals);
    puf_close(env);
    free(env);
    free(obs);
    free(buffers);
    free(cursor);
    free(assigned);
    free(rng);
    free(pool);
    free(starts);
    free(ends);
    free(stations);
    free(lanes);
    free(nearest);
    free(work.tasks);
}

int main(int argc, char** argv) {
    if (argc < 2 || argc > 7) {
        fprintf(stderr, "usage: %s <checkpoint|wait|external> [layout|education|all]"
            " [instances] [ticks] [hidden] [layers]\n", argv[0]);
        return 2;
    }
    int instances = argc > 3 ? atoi(argv[3]) : 10;
    int ticks = argc > 4 ? atoi(argv[4]) : 5000;
    int hidden = argc > 5 ? atoi(argv[5]) : 128;
    int layers = argc > 6 ? atoi(argv[6]) : 2;
    assert(instances > 0 && instances <= 10 && ticks >= 64 && hidden > 0 && layers > 0);
    const char* selection = argc > 2 ? argv[2] : "education";
    int external = !strcmp(argv[1], "external");
    FILE* state = NULL;
    FILE* action = NULL;
    if (external) {
        const char* number = getenv("WAREHOUSE_CONTROLLER_FD");
        assert(number && atoi(number) > 2);
        int fd = atoi(number);
        state = fdopen(fd, "wb");
        action = fdopen(dup(fd), "rb");
        assert(state && action);
    }
    Weights* weights = external || !strcmp(argv[1], "wait") ? NULL : load_weights(argv[1]);
    assert(weights || external || !strcmp(argv[1], "wait"));
    puts("layout,agents,seed,ticks,arrivals,throughput,rolling_p10_32,overdue_fraction");
    int groups = 0;
    int education = !strcmp(selection, "education");
    if (education || !strcmp(selection, "rhcr-fulfillment-192")) {
        run_group(0, 192, instances, ticks, weights, hidden, layers, state, action);
        groups++;
    }
    for (int i = 0; i < sizeof(layouts) / sizeof(*layouts); i++) {
        if (!education && strcmp(selection, "all") && strcmp(selection, layouts[i].name)) {
            continue;
        }
        for (int j = 0; j < 3 && layouts[i].fleets[j]; j++) {
            if (education && layouts[i].fleets[j] > 192) {
                continue;
            }
            run_group(i, layouts[i].fleets[j], instances, ticks, weights, hidden, layers,
                state, action);
            groups++;
        }
    }
    if (external) {
        fclose(state);
        fclose(action);
    }
    free(weights);
    return groups ? 0 : 2;
}

[![Discord](https://dcbadge.limes.pink/api/server/puffer?style=plastic)](https://discord.gg/puffer)
[![Twitter](https://img.shields.io/twitter/url/https/twitter.com/cloudposse.svg?style=social&label=Follow%20%40jsuarez)](https://twitter.com/jsuarez)

PufferLib is a fast and sane reinforcement learning library that can train tiny, super-human models in seconds. The included learning algorithm, hyperparameter tuning, and simulation methods are the product of our own research. All our tools are free and open source. Need a high performance environment for your application? We build them professionally and offer training + extended support. Contact jsuarez🐡puffer🐡ai.

All of our documentation is hosted at [puffer.ai](https://puffer.ai "PufferLib Documentation"). @jsuarez5341 on [Discord](https://discord.gg/puffer) for support. Post there before opening issues. We're always looking for new contributors!

## Warehouse routing project

We train a shared policy to move robots through a warehouse without blocking
each other. Robots see a local patch of the grid and choose a cardinal move
or wait. Each arrival earns +1 and assigns a new goal. This is a lifelong
routing simulator, not a model of order fulfillment.

- **Train:** `ocean/pogema/pogema.h` is the C environment; `config/pogema.ini`
  configures maps and PPO. The project pretrains movement on procedural open
  maps and mazes, then fine-tunes on warehouses while retaining some general
  practice. Prior Mixed is the selected checkpoint from that mixed run.
- **Evaluate:** [the warehouse benchmark](benchmark/README.md) runs matched
  layouts and goal streams for 5,000 ticks. Report arrivals/tick, rolling
  p10 throughput, and overdue robot-time. [Results and protocol](PRESENTATION_HANDOFF.md).
- **Try it:** [browser demo](https://bryxosmmm.github.io/pogema-demo/) or run
  the native preview below. The demo is separate from the training project.

```sh
bash build.sh pogema --cpu
./pogema /path/to/prior-mixed.bin --env.map_generator=warehouse \
  --env.width=16 --env.height=16 --env.num_agents=12 \
  --env.on_target=2 --env.collision_system=2 --env.max_episode_steps=5000
```

Omit the checkpoint to run without the trained policy. Training checkpoints
and raw results are local artifacts, not tracked in this repository.

## POGEMA Ocean environment

`ocean/pogema/pogema.h` implements the standard
[POGEMA](https://github.com/Cognitive-AI-Systems/pogema) task semantics in native C,
referenced against revision `91bbceea20ab5e7fbb44727abb00209bbc759147`.
Configuration, map loading, generation, simulation, and rendering need **no
Python**. It uses the existing Ocean buffers, policy, and trainer.

```sh
bash build.sh pogema --cpu
./pogema
# On a CUDA training machine:
bash build.sh pogema
./pogema train
```

The initial training recipe in `config/pogema.ini` uses the default MLP
encoder/decoder and 128-wide, two-layer MinGRU core, not a custom CNN.
Its 10M budget rounds down to 9,961,472 agent-steps (38 full rollout batches).
Gamma 0.99 and GAE lambda 0.95 follow the
[Python baseline defaults](https://github.com/Tviskaron/pogema-baselines/blob/main/appo/utils/config_validation.py);
the native optimizer keeps learning rate 0.001 rather than copying Adam's rate.
PPO clip 0.1, entropy 0.003, value coefficient 0.5, and gradient norm limit 1.0
are starting hyperparameters, not a tuned recipe. The first RTX 3090 smoke
run completed and produced loadable weights, but did not improve agent success
over its untrained baseline.

The default task has 16 agents on a random 32×32 map, obstacle density 0.3,
empty space beyond the enclosing wall, and a 256-step horizon. Actions are
stay/up/down/left/right. `collision_system` accepts `priority`, `block_both`,
or `soft` (also 0/1/2). Soft preserves upstream's vertex-conflict ordering,
swap rejection, cascading cancellations, and legal movement cycles.
`on_target` accepts `finish`, `nothing`, or `restart` (also 0/1/2):
disappear on arrival, cooperative completion, or lifelong goal replacement.
Cooperative reward is only given when all agents occupy their goals together.

### Native task data

`env.width` and `env.height` select rectangular generated maps; both zero use
`env.size`. `env.map_path` loads a whitespace-separated rectangular ASCII map.
It supports upstream's `.`, `#`, `a`–`z` starts, `A`–`Z` targets, and `@/$/!`
pool markers. Lettered agents/targets are sorted by label and infer the agent
count. With pool markers present, `.` belongs to both pools, `@` only to
starts, `$` only to targets, and `!` to neither. Without pool markers, plain
free cells use the connected-component task generator.

Coordinates are zero-based row/column pairs. Set `agents_xy`, `targets_xy`,
`possible_agents_xy`, and `possible_targets_xy` as flat comma-separated lists.
`goal_lengths` partitions `targets_xy` into per-agent sequences; absent lengths
mean one target per agent. Lifelong explicit sequences require at least two
entries and cycle in the configured order, including repeated coordinates.
Sequences also work with randomly generated starts. Candidate start and goal
pools are shuffled independently, so they may overlap, as upstream permits.
Unconstrained generation instead pairs distinct, disjoint starts/goals within
connected components. Without explicit sequences, lifelong goals come from a
configured target pool or, otherwise, the agent's connected component. Pools
are not silently connectivity-filtered.

For longer tasks, `env.task_path` reads another **native INI** containing an
`[env]` section. Its task settings override those in `config/pogema.ini` and
the command line. Paths are relative to the working directory. For example:

```ini
[env]
num_agents = 2
width = 8
height = 4
density = 0
max_episode_steps = 128
collision_system = soft
on_target = restart
agents_xy = 0,0,3,7
targets_xy = 0,7,0,0,3,0,3,7
goal_lengths = 2,2
```

Run it with `./pogema --env.task_path=path/to/task.ini`. Set `vec.total_agents`
to a multiple of the task's agent count for training. Native map paths replace
Python's in-process map registry; no Python objects or setup converter are used.

### Procedural warehouses

`warehouse` (or `2`) generates long shelf rows with staggered one-cell crossings
and open side lanes. Each reset samples distinct starts from side staging and
distinct initial goals along the shelf faces. In lifelong mode, new goals
continue to come from shelf faces. The map stays the same size as the fleet
grows until the side lanes no longer fit all starts; at the default `size=32`,
32 through 192 agents all use a 48×32 grid. Set both `width` and `height` to
lock the dimensions explicitly (minimum 18×16).

For benchmark-style lifelong training, start from a CUDA build:

```sh
./pogema train --env.map_generator=warehouse --env.collision_system=soft \
  --env.on_target=restart --env.num_agents=128 --env.max_episode_steps=256
```

Keep the published `wfi_warehouse` map and scenarios separate for evaluation.

### Procedural mazes

Set `env.map_generator=maze` (or `1`) to generate a fresh connected maze at
every episode reset. `random` (or `0`) remains the default obstacle generator.
The maze path is native C and reuses existing reset scratch buffers: no
additional heap allocation, Python runtime, or per-step generator work.

```sh
bash build.sh pogema --cpu
./pogema --env.map_generator=maze --env.maze_corridor_width=1 \
  --env.maze_loop_fraction=0.05 --env.max_episode_steps=1024
# Use the same env overrides with ./pogema train on a CUDA build.
```

| Parameter | Meaning |
|---|---|
| `maze_corridor_width` | Positive integer passage/junction width in grid cells; default 1 |
| `maze_loop_fraction` | Fraction of missing coarse-lattice connections opened after tree generation, rounded to nearest integer; default 0.05, range [0, 1] |

An iterative randomized depth-first search carves a spanning tree of junctions,
then samples additional connections without replacement. With width 1 and
fraction 0, the actual free-cell graph is a tree: every pair has a unique route.
Added connections create bypasses; fraction 1 opens every coarse-lattice edge.
For C columns and R rows of junctions, the number added is
`floor(maze_loop_fraction * (C - 1) * (R - 1) + 0.5)`.
This is also the free-cell graph's cycle rank for width 1. Wider junctions
contain additional internal cycles, so the coarse count is not their cell-level
cycle rank.

Each dimension accommodates `floor((dimension - 1) / (width + 1))` junctions.
The interior has a wall border; unused trailing rows/columns stay walls. Odd,
even, and rectangular dimensions are supported without changing the requested
map size. Increasing passage width at fixed dimensions reduces junction count:
it changes both capacity and network size, not capacity alone.

DFS deliberately favors winding corridors; it does not sample spanning trees
uniformly. Narrow corridors, bridges, and limited bypasses target structured
navigation and coordination challenges, not a certified hardness score.
[Connectivity research](https://ojs.aaai.org/index.php/ICAPS/article/view/31508)
finds an empirical, non-monotonic relationship between connectivity and MAPF
hardness; [PRIMAL2](https://arxiv.org/abs/2010.08184) studies coordination in
structured narrow-corridor environments. No spectral eigensolver runs at reset.

Maze interiors ignore `density`. Maze mode rejects `map_path`, explicit
start/target coordinates, goal sequences, and candidate coordinate pools:
fixed coordinates cannot safely describe a newly generated map each episode.
Starts and goals use the existing connected-component sampler and remain
distinct and disjoint. Initialization rejects insufficient free space.
Connectivity and individual reachability do **not** certify joint solvability;
especially narrow tree mazes can produce impossible assignments. Longer paths
also need a suitable explicit horizon: maze mode does not silently change it.

Actions, observations, rewards, collision modes, and goal behavior are unchanged.
Loaded maps and existing random-map generation keep their original behavior.
The maze tests in `tests/test_pogema.c` check cell-level connectivity, passage
geometry, cycle counts, placement, seed reproducibility, and small-map capacity.

### Observation schemas

All fields are contiguous float32, without normalization or omitted dictionary
fields. Let `P = (2R+1)²` and `G` be the full padded global grid size.

| Build setting | Upstream mode | Buffer order |
|---|---|---|
| `POGEMA_OBSERVATION=0` | `default` | Obstacles `[P]`, occupancy `[P]`, clamped own target `[P]` |
| `POGEMA_OBSERVATION=1` | `POMAPF` | Obstacles `[P]`, occupancy `[P]`, relative xy `[2]`, relative target xy `[2]` |
| `POGEMA_OBSERVATION=2` | `MAPF` | POMAPF fields, global obstacles `[G]`, global xy `[2]`, global target xy `[2]` |

Relative coordinates are measured from the agent's episode start; global
coordinates include upstream's artificial border. Occupancy includes the
observing agent while active. Named offsets are `POGEMA_XY`,
`POGEMA_TARGET_XY`, `POGEMA_GLOBAL_MAP`, `POGEMA_GLOBAL_XY`, and
`POGEMA_GLOBAL_TARGET_XY`. Immutable global obstacle fields are written once
per reset, not recopied every step.

Ocean tensor shapes are compile-time constants. Rebuild both environment and
policies to change radius or schema:

```sh
POGEMA_RADIUS=3 POGEMA_OBSERVATION=1 bash build.sh pogema --cpu
POGEMA_OBSERVATION=2 POGEMA_MAP_WIDTH=8 POGEMA_MAP_HEIGHT=4 \
  bash build.sh pogema --cpu
```

The default radius is 5 (363 values in default mode). MAPF builds require the
exact configured map dimensions. Optional task `obs_radius` and
`observation_type` fields assert compatibility; `0`/`auto` use the compiled
schema. Agent capacity defaults to 1,024 and can be changed at build time with
`POGEMA_MAX_AGENTS`. Incompatible shapes fail rather than truncating data.

### Lifecycle, metrics, and performance

`pogema_step` performs a raw transition without autoreset, retaining the final
world state. `puf_step` adapts that transition to Ocean: solved or timed-out
worlds reset together, retaining rewards and marking all slots terminal.
`Env.terminated`, `Env.truncated`, and `Env.last_active` retain separate
last-transition flags across autoreset. At a world boundary,
`Env.final_observations` contains the pre-reset observations in agent-major
order; the bound Ocean observations contain the next episode's reset state.
Finished slots remain inactive, terminal, and zero-reward until world reset.

Ocean's single terminal buffer is the union of termination and truncation.
The existing trainer therefore does not distinguish them for time-limit
bootstrapping; separate native flags are available to consumers that do.
This is an explicit trainer-interface adaptation, not a change to the task's
termination/truncation conditions.

Logs include `perf`, `score`, episode length, deliveries per tick, and the
one-shot benchmark metrics `ISR`, `CSR`, `SoC`, and `makespan`.
Lifelong playback shows deliveries per tick over the last 32 ticks.
`throughput_p10_32` averages the per-episode 10th percentile of those rolling
rates, excluding the first 32 ticks from the windows. Episodes shorter than
64 ticks have no such window and contribute zero.

Simulation state, task arrays, scratch, and final-observation storage use one
allocation at init. Stepping and reset allocate nothing. Collision scratch
touches agent source/destination cells rather than clearing the whole map.
Invalid tasks fail with assertions; generated maps have up to ten retries
instead of returning fewer agents than Ocean's fixed batch requires.
Native randomness is reproducible but intentionally not NumPy-seed-compatible.

The resizable Raylib preview uses a near-black background, thin blue-gray grid,
and rounded pale-cyan walls, including the real enclosing wall. Other agents
are teal; the selected agent, its goal ring, and dashed observation boundary
are pink. Only the selected agent's goal is shown to avoid clutter.
**Tab** selects an agent; **Shift+arrows/WASD** controls it.
In the native viewer, **1–4** select 1–4 simulation steps per second;
**0** restores the default 60 steps/s. Rendering stays independent of stepping,
and the header shows the selected rate. Headless evaluation is unaffected.

`tests/test_pogema.c` includes an independent scalar reference for upstream
collision ordering and exhaustive three-agent transitions, plus tests for
all observation schemas, native task/map loading, sequence cycling, target
pools, metrics, inactive agents, truncation, and final-observation retention.

### Topology generation prototype

`scripts/topology_maps.py` is an offline Python exploration tool requiring NumPy
and Pillow, not an environment dependency. It generates seeded spanning trees,
braided lattices, single-cut lobes, hierarchical separators, community rings,
and annular networks, then carves connected room-and-corridor grids.

```sh
python3 scripts/topology_maps.py --seed 42 --output build/topology/seed42
python3 scripts/topology_maps.py --family cut --seed 42 --demand-seed 9 \
    --cross-demand 0.5 --corridor-width 3 --output build/topology/cut-half
./pogema --env.task_path=build/topology/seed42/cut.ini
```

Each family exports a `.map` grid, native `.ini` task with an absolute map path,
`.json` graph/assignment metadata, and `.png` preview; `gallery.png` compares
the generated layouts. `--side` controls the room lattice, `--extra-edges`
controls added cycle opportunities, and `--agents` sets an even population.
Map and demand seeds are independent. Cross-demand is the requested fraction
of each side's agents assigned opposite-side goals, rounded to whole agents.

Cycle rank, bridges, articulation points, and normalized-Laplacian lambda2
describe the room graph, not the full free-cell graph or guaranteed solver
difficulty. The generator checks raster connectivity and unintended corridor
contacts. Starts/goals are unique and individually reachable; joint MAPF
feasibility and feasibility within the exported 1024-step horizon are not
certified. Existing native generation and training defaults are unchanged.


## Smart Buildings Ocean environment

`ocean/smart_buildings` is a native C port of the
[2026 competition starter kit](https://github.com/smart-buildings-2026/starter-kit),
revision `23a4560df0e2fe61054dd21066fa0c4b5da2c79c`. It preserves the full
control-volume thermal grid, interior mass, implicit air-side coupling,
convection, stochastic occupancy, HVAC, observation normalization, and reward.
Python/SciPy construct scenario assets once; native stepping has no Python
callbacks. Immutable sparse factors are memory-mapped and shared between
environments using the same scenario. Per-environment state and scratch use one
allocation at creation, with no stepping allocations. The observation-index
table and renderer state live directly in `Env`; pixel storage is allocated
only on first render, so headless environments do not pay for it.

**Environment only:** no trainer or encoder changes. The environment exposes
genuine categorical run bits and continuous controls through `ACT_SIZES`.
The existing native trainer rejects mixed categorical/continuous heads; this
port does not disguise that limitation by discretizing controls or thresholding
Gaussian run commands. The CPU preview below runs without a policy checkpoint.

### Build assets and preview

From this checkout, using `uv`:

```sh
starter=/tmp/puffer-smartbuildings-upstream
git clone https://github.com/smart-buildings-2026/starter-kit.git "$starter"
git -C "$starter" checkout 23a4560df0e2fe61054dd21066fa0c4b5da2c79c
uv venv --python 3.12 "$starter/.venv"
uv pip install --python "$starter/.venv/bin/python" -e "$starter"
uv run --project "$starter" --no-sync python ocean/smart_buildings/export.py \
  --starter-kit "$starter" --all --output resources/smart_buildings
bash build.sh smart_buildings --cpu
./smart_buildings
```

Skip clone/setup if the starter kit and its uv environment already exist.
Use `bash build.sh`, not the macOS system Bash 3 shebang: the existing build
script requires modern Bash. No GPU is needed for the environment or preview.

`--all` compiles all 30 shipped scenarios. For one generated scenario, replace
`--all` with `--config path/to/config.gin` and pass a `.puf` filename to
`--output`. Config paths may be absolute or relative to the starter kit.
The compiler targets the competition generator's Boiler, one-VAV-per-zone,
distance-bounded convection, and time-invariant exterior film coefficient.
Unsupported simulator variants fail explicitly rather than being approximated.

Assets include exact sparse LU factors and therefore occupy approximately
55–212 MB per shipped scenario. Weather variants have different exterior
heat-transfer coefficients and need separate thermal operators. Generated
assets, their original participant metadata JSON, and `layout.h` are local
build products. Re-exporting publishes a new asset atomically; already mapped
environments retain the old immutable asset until closed.

`layout.h` derives capacities from the exported asset set, without truncating
rooms or AHUs. Rebuild the environment and any policies if those capacities
change. `env.scene_path` accepts a file, directory, or glob. Sorted matches are
assigned by `Env.rng % scenario_count`, so vectorized environments can cover
different buildings/weather without changing tensor shapes.

Select a scenario explicitly:

```sh
./smart_buildings \
  --env.scene_path=resources/smart_buildings/building_train_1_fairbanks_1.puf
```

Without a checkpoint, run bits start OFF and continuous commands start at zero
in normalized space. **Shift+Space** toggles the plant run bits; **Shift+R**
resets. The resizable Raylib preview shows the actual thermal grid.

The reference Gym environment terminates after 8,641 steps. The core preserves
that behavior. `config/smart_buildings.ini` explicitly sets `episode_steps=8640`
to match the competition scorer's 30-day, five-minute window. Omit that setting
or set it to 8,641 for the Gym horizon. Ocean automatically resets at the
configured boundary while retaining the terminal step's reward.

### Structured Ocean buffers

Following Drive/Craftax, observations use named fixed-size blocks in a
contiguous **float32** buffer, with zero-padded absent entities:

- Each zone: six original sensor/control observations, presence flag, parent
  AHU index. Field order is `SbZoneField` in `scene.h`.
- Each AHU: fifteen original observations and a presence flag, ordered by
  `SbAhuField`.
- Water system: seven observations, ordered by `SbWaterField`.
- Global block: original time, comfort-mode, and occupancy features, with names
  retained in the companion metadata JSON.

Sensor values retain the starter kit's exact normalization, including fields
that upstream leaves in physical units. No integer quantization or new encoder.
With all shipped scenarios, capacities are 85 zones, 9 AHUs, and 51 global
features: 882 observation floats and 209 action heads.

Actions are laid out as:

1. Categorical AHU run bits, then the water-system run bit (`0`/`1`).
2. Three continuous controls per AHU: temperature, pressure, recirculation.
3. Water temperature and pressure.
4. Damper and reheat controls per zone.

Continuous commands use `[-1, 1]`; like Ocean's continuous environments, the
adapter clips latent commands at actuator bounds. Invalid/non-finite active
commands fail. Absent controls are ignored: categorical masks permit only OFF;
continuous mask entries are zero. Device ordering is recorded in the JSON.
Action denormalization preserves NumPy's intermediate float32 rounding, even
when the host compiler supports fused multiply-add.

`Log` reports episode return/length, mean comfort/energy/carbon regrets, and
`perf = 1 + mean_reward`. The upstream regret is not necessarily bounded by one.
Resets preserve the reference's random streams, occupant state, and last sensed
thermostat window. Seed zero reproduces the exported reference RNG states;
nonzero Ocean seeds reseed per-environment convection and occupancy streams.
Collisions with the reserved reference snapshots are remapped at initialization.

Compiled assets are trusted compiler outputs: file, layout, and allocation
invariants use plain asserts. Native action validation remains explicit and
rejects invalid commands before advancing state.

### Reference verification

The comparison ABI opens assets with `puf_sb_open(path, seed)`; asset/setup
failures assert rather than returning an error buffer.

Build the small comparison C ABI and run it in the starter kit's uv environment:

```sh
mkdir -p build
cc -O2 -ffp-contract=off -shared -fPIC ocean/smart_buildings/native.c \
  -o build/libsmart_buildings.so -lm -lpthread
uv run --project "$starter" --no-sync python ocean/smart_buildings/compare.py \
  --starter-kit "$starter" \
  --scene resources/smart_buildings/building_train_1_fairbanks_1.puf \
  --library build/libsmart_buildings.so --steps 96 --policy random --reset-at 48
```

The comparison checks every original observation, reward, thermal-grid cell,
interior-mass temperature, and Gym terminal against the real upstream simulator.
`--policy pid_water` exercises the official baseline controller.
`ocean/smart_buildings/check.c`, linked with the usual Ocean Raylib flags,
checks inactive-entity isolation, fractional controls, autoreset boundaries and
reward retention, tank rate limits, reset persistence, and invalid-action
atomicity, plus distinct convection noise for different vector seeds. Pass an
exported scenario filename to its executable.

## WebAssembly preview in Tern

CPU-compatible Ocean environments can run locally as WebAssembly, with Raylib
rendering through WebGL. Breakout works in Chromium and Tern's native macOS
browser pane; no rendering plugin or trainer changes are required.

```sh
nix shell --inputs-from . nixpkgs#emscripten --command bash build.sh breakout --web
python3 -m http.server 8765 --bind 127.0.0.1 --directory build/web/breakout
```

With that server running, open the demo beside the current pane:

```sh
tern ctl browser open http://127.0.0.1:8765/game.html
```

The same URL works in an ordinary browser. The canvas fits the available width
and height while retaining its aspect ratio and simulation resolution. Click
the game, then hold **Left Shift + A/D** or **Left Shift + arrow keys** to take
control; release Shift to resume the loaded policy.

For pretrained inference, the existing build reads weights from
`$PUFFER_WEBSITE_DIR/docs/assets/models/breakout_web_weights.bin` (preferred) or
`breakout_weights.bin`, plus optional `config/breakout_web.ini`. That directory
defaults to `../docker/puffer.ai`; policy dimensions must match the checkpoint.
Without weights, the environment still runs with manual controls. The tested
local demo stages the preserved replay checkpoint under
`build/wasm-breakout-site/docs/assets/models/breakout_weights.bin`; rebuild it
with `PUFFER_WEBSITE_DIR="$PWD/build/wasm-breakout-site"` before the build command.
This is local simulation and CPU inference, not CUDA training or a video stream.

### Constellation sweep viewer

The standalone Constellation dashboard also has a browser build:

```sh
nix shell --inputs-from . nixpkgs#emscripten --command bash build.sh constellation --web
python3 -m http.server 8766 --bind 127.0.0.1 --directory build/web/constellation
```

With the server running, open it in the current Tern window:

```sh
tern ctl browser open http://127.0.0.1:8766/game.html
```

This loads `resources/constellation/experiments.ini` and its existing Raylib
controls and WebGL shaders. The fixed-width dashboard scales to fit the pane;
zoom the pane for more readable labels. The cache is bundled at build time,
not connected to live training or remote logs. Rebuild after refreshing it.
The web heap starts at 64 MiB and can grow. The native build remains
`bash build.sh constellation`, producing `./seethestars`.

## Tern training dashboard

The native dashboard mirrors PufferLib's console: stats, rollout/train timings,
losses, GPU/VRAM/RAM usage, and environment metrics. The trainer is unchanged.

Link the plugin on the machine running Tern:

```sh
tern plugin link "$PWD/plugins/puffer-dashboard"
```

On the GPU host, after building `./puffer`, capture training from a persistent
session (for example tmux):

```sh
python3 scripts/tern_dashboard.py run build/train.pufferdash -- ./puffer train
```

On your Mac, verify the host's SSH key with your usual SSH login, then attach:

```sh
python3 scripts/tern_dashboard.py follow root@HOST \
  /puffertank/puffer/build/train.pufferdash build/train-local.pufferdash \
  --port PORT --identity ~/.ssh/id_ed25519
tern open build/train-local.pufferdash
```

SSH aliases work too; pass `--port` explicitly for a nonstandard port.
The viewer uses one persistent SSH connection and requires only Python's standard
library and SSH. It does not need Tern installed on the GPU host, and closing the
viewer does not stop the remote trainer.

For the configured Vast run, choose **Watch current PufferLib training** in
Tern's command picker. It opens beside the focused pane in the same window,
starts the SSH observer in the background, and needs no separate terminal.
Repeating the command focuses that dashboard and reattaches after a disconnect.
Each job has one shared local observer, including across panes and plugin reloads;
it continues until the remote run ends even if the dashboard is closed.

The command reads `build/vast/dashboard.json` in this checkout. Configure another
run with this job descriptor; `remote` and `output` must be absolute paths, and
the output cache should be unique to that job:

```json
{
  "kind": "puffer-dashboard-job",
  "schema": 1,
  "host": "root@GPU_HOST",
  "port": 22222,
  "identity": "~/.ssh/id_ed25519",
  "remote": "/puffertank/puffer/build/run-01.pufferdash",
  "output": "/absolute/local/path/run-01.pufferdash"
}
```

This command attaches to a captured run; it does not rent a GPU, launch training,
or stop training. Completed caches remain viewable without an SSH connection.

For each new rental, launch the trainer through `tern_dashboard.py run`, then
update the descriptor's SSH endpoint and snapshot paths before choosing Watch.
Wait until the remote snapshot exists before attaching. A plain
`./puffer train | tee train.log` does not create a snapshot, and the descriptor
does not automatically follow `build/vast/instance.json` to a new rental.

For manual `run`/`follow`, use fresh output filenames; existing artifacts are not
overwritten. The palette command reuses its job-specific managed cache.
The capture saves complete stdout beside the snapshot as
`.pufferdash.log`; the small `.pufferdash` file holds the latest complete dashboard
and remains viewable after training. **Browse PufferLib dashboards…** in Tern's
command picker opens the Files browser, which includes gitignored log directories.
Select a snapshot and press Enter, or open its path with `tern open`.

The layout uses three columns in wide panes and stacks them in narrow panes.
The pufferfish moves through a native CSS transform animation, independent of
metric polling; hidden panes and reduced-motion settings pause it.

The adapter reads the existing non-TTY console output rather than adding a logging
API to PufferLib. Values retain the console's rounding and truncation. A changed
upstream dashboard layout is reported as an error rather than guessed. Completed
INI logs alone cannot supply the live panel or its losses.

## Star to puff up the project!

<a href="https://star-history.com/#pufferai/pufferlib&Date">
 <picture>
   <source media="(prefers-color-scheme: dark)" srcset="https://api.star-history.com/svg?repos=pufferai/pufferlib&type=Date&theme=dark" />
   <source media="(prefers-color-scheme: light)" srcset="https://api.star-history.com/svg?repos=pufferai/pufferlib&type=Date" />
   <img alt="Star History Chart" src="https://api.star-history.com/svg?repos=pufferai/pufferlib&type=Date" />
 </picture>
</a>

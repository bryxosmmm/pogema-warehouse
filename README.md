[![Discord](https://dcbadge.limes.pink/api/server/puffer?style=plastic)](https://discord.gg/puffer)
[![Twitter](https://img.shields.io/twitter/url/https/twitter.com/cloudposse.svg?style=social&label=Follow%20%40jsuarez)](https://twitter.com/jsuarez)

PufferLib is a fast and sane reinforcement learning library that can train tiny, super-human models in seconds. The included learning algorithm, hyperparameter tuning, and simulation methods are the product of our own research. All our tools are free and open source. Need a high performance environment for your application? We build them professionally and offer training + extended support. Contact jsuarez🐡puffer🐡ai.

All of our documentation is hosted at [puffer.ai](https://puffer.ai "PufferLib Documentation"). @jsuarez5341 on [Discord](https://discord.gg/puffer) for support. Post there before opening issues. We're always looking for new contributors!

## POGEMA Ocean environment

`ocean/pogema/pogema.h` is a native C implementation of the
[POGEMA](https://github.com/Cognitive-AI-Systems/pogema) grid-world dynamics,
referenced against upstream revision `91bbceea20ab5e7fbb44727abb00209bbc759147`.
It uses the standard Ocean interface and existing policy/trainer; Python is
not involved in stepping.

```sh
bash build.sh pogema --cpu
./pogema
# On a CUDA training machine:
bash build.sh pogema
./pogema train
```

The default task has 16 agents on a random 32×32 map, obstacle density 0.3,
and a 256-step horizon. Five actions are stay/up/down/left/right. Observations
are contiguous float32 obstacle, agent-occupancy, and clamped-target planes,
with fixed radius 5: `3 × 11 × 11 = 363` values per agent. Occupancy includes
the observing agent. Change the observation radius in the header and rebuild
both environment and policies if a different tensor shape is needed.

`env.collision_system` selects priority (0), block-both (1), or soft (2).
Soft preserves upstream's swap rejection, vertex-conflict priority, cascading
cancellations, and legal movement cycles. `env.on_target` selects finish and
disappear (0), cooperative completion with agents remaining present (1), or
lifelong goal replacement (2). Cooperative reward is only given when **all**
agents are on their goals together; lifelong reward is per delivery.

Map generation pairs globally shuffled cells within connected components.
Initial starts and goals are distinct and disjoint; lifelong targets remain
reachable. Generation fails with an assertion after ten unsuccessful map
attempts instead of hanging on an overcrowded configuration. Native seeds are
repeatable, but do not reproduce NumPy's random maps or goal sequences.
This Ocean interface provides generated square maps and default three-plane
observations, not POGEMA's Python wrappers, map registry, or dictionary APIs.

Finished agents retain fixed buffer slots, zero reward, and terminal state
until the shared world ends. The world auto-resets when solved or timed out,
retaining the final rewards and marking every slot terminal for recurrent
state reset. Logs include success fraction (`perf`, or deliveries per
agent-step in lifelong mode), collective success (`score`), return per agent,
episode length, and total deliveries per world-step (`throughput`).

All simulation storage is allocated once at init. Stepping allocates nothing;
collision scratch touches agent source/destination cells rather than clearing
the whole map. Rendering uses circles for agents, matching outlines for goals,
and a white ring for the selected agent. **Tab** selects an agent;
**Shift+arrows/WASD** controls it.

`tests/test_pogema.c` covers collisions, cycles, goal modes, terminal/reset
semantics, observation boundaries, task-generation invariants, deterministic
reset, and randomized lifelong rollouts. The native transition logic was also
compared against upstream on identical states and actions.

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

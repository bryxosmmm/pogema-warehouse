# Pogema Warehouse Routing

We train a shared policy to move robots through a warehouse without blocking each other. Each robot sees nearby obstacles, other robots, and its own goal direction; it can move one cell or wait. An arrival earns +1 and assigns a new goal. This is a lifelong routing simulator, not an order fulfillment model.

[Try the browser demo](https://bryxosmmm.github.io/pogema-demo/) · [Evaluation protocol](benchmark/README.md) · [Results and experiment history](PRESENTATION_HANDOFF.md)

## Run the simulator

Use Bash, Clang and OpenMP. `build.sh` downloads Raylib 5.5 if needed. No Python or GPU is needed to play.

```sh
bash build.sh pogema --cpu
./pogema /path/to/prior-mixed.bin --env.map_generator=warehouse \
  --env.width=16 --env.height=16 --env.num_agents=12 \
  --env.on_target=2 --env.collision_system=2 --env.max_episode_steps=5000
```

Omit the checkpoint path to run without the trained policy. In the native preview, Tab selects a robot; hold left Shift and use WASD or arrows to move it. Keys 1–4 change playback speed; 0 restores the default.

## Train and evaluate

- **Simulator:** `ocean/pogema/pogema.h` implements native C dynamics, procedural warehouses and mazes, and local observations. `config/pogema.ini` documents the environment and PPO knobs.
- **Training:** `bash build.sh pogema` builds the [PufferLib](https://puffer.ai) CUDA trainer; run `./puffer train` with config overrides. Our recipe pretrains movement on procedural open maps and mazes, then fine-tunes on warehouses while retaining general practice. Prior Mixed is the selected checkpoint from that mixed run. See the [experiment handoff](PRESENTATION_HANDOFF.md) for run settings and limitations; the CLI defaults do not reproduce Prior Mixed by themselves.
- **Evaluation:** `benchmark/` evaluates policies on matched published layouts and goal streams. The headline score is mean goal arrivals per tick over 5,000-tick runs. Also report rolling p10 throughput and overdue robot-time. The [benchmark README](benchmark/README.md) has the commands and map sources.

Training checkpoints and raw results are local artifacts, not tracked here. The browser demo bundles the selected Prior Mixed weights in its [separate repository](https://github.com/bryxosmmm/pogema-demo).

## Acknowledgments

Thanks to the [PufferLib](https://github.com/PufferAI/PufferLib) developers for the RL training and inference stack, and to the [POGEMA](https://github.com/Cognitive-AI-Systems/pogema) developers for the grid-world environment and movement rules our native C simulator is based on.

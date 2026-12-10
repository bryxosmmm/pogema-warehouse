# Lifelong warehouse routing benchmark

From the repository root:

```sh
python3 benchmark/prepare.py
bash benchmark/build.sh
build/warehouse-benchmark/warehouse path/to/checkpoint.bin > results.csv
```

The native C executable uses PufferLib's CPU checkpoint inference and Pogema transitions. It runs headless, preallocates working state, and uses no Python during evaluation. No PufferLib source changes are required. The CPU runner samples policy actions. Compare checkpoints using the same build and platform; floating-point inference and policy sampling may differ across platforms.

Arguments after the checkpoint are `[layout|education|all] [instances] [ticks] [hidden] [layers]`. Defaults: `education 10 5000 128 2`. The educational suite caps fleets at 192 robots and adds `rhcr-fulfillment-192`, using all 192 of the released map's designated starts. `all` explicitly selects the original published-map suite below. `wait` in place of a checkpoint is a zero-movement control.

| Track | Layout keys | Fleet sizes |
|---|---|---|
| [RHCR fulfillment](https://arxiv.org/abs/2005.07371) | `rhcr-fulfillment` | 60, 100, 140 |
| RHCR directed sortation | `rhcr-sortation` | 200, 600, 1000 |
| [Zhang et al. home-location](https://arxiv.org/abs/2305.06436) | `home-conventional`, `home-optimized` | 40, 88 each |
| Zhang et al. workstation | `station-conventional`, `station-optimized` | 100, 200 each |
| [2023 League of Robot Runners examples](https://github.com/MAPF-Competition/Benchmark-Archive) | `warehouse_large`, `sortation_large` | 1000/2000/3000 and 1200/2400/5000 |

**20 groups × 10 instances = 200 runs per policy.** Report by layout and fleet size. The ten instances are not independent layouts. Prepared data and cached originals live under `build/warehouse-benchmark/`. `prepare.py` pins every upstream revision. Map conversion preserves occupied and traversable cells; it transposes the RHCR sortation grid into the paper's orientation and preserves its directed edges.

- RHCR fulfillment and Zhang home-location: designated starts and shelf endpoints. Zhang workstation: starts on traversable cells and alternating shelf and workstation goals.
- RHCR sortation: traversable starts, alternating eject cells and nearest induct cells by directed shortest-path distance. The policy samples only lane-legal actions. This follows the paper's closest-station rule, not the released RHCR solver's queue-aware station assignment.
- Competition scale: published starts and task lists; each robot follows a fixed round-robin stream. The ten instances shift the starting row through that stream, not the starts. The stream wraps, skipping zero-length legs; incomplete final round-robin rows are omitted. No headings or rotations. This is a fixed-assignment routing adaptation, not a competition score reproduction.

Each policy gets the same per-robot destination sequence, revealed one goal at a time. No resets inside a run. All tracks use native Pogema soft collisions; published maps do not imply published simulator or leaderboard parity.

**Metrics:** fleet goal arrivals/tick; p10 of 32-tick rolling arrival rates after the first 32 ticks of warm-up; fraction of robot-ticks whose assigned goal age exceeds 256 ticks, including goals unfinished at the horizon. Report the metrics separately; short trips and long trips should not be pooled into one leaderboard score.

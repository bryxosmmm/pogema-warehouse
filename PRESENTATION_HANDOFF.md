# Presentation handoff: learning reusable multi-robot movement

## Executive summary

We trained a shared local policy for lifelong multi-agent pathfinding (MAPF): robots repeatedly move to assigned cells on a grid. The goal is to learn movement that transfers to warehouse layouts, then specialize without losing coordination. This is **a discrete routing and coordination simulator**, not a physical warehouse, task assignment system, or order-fulfillment model. Say **goal arrivals**, not orders, packages, or picks.

Main results:

1. **Adaptive procedural practice learned coordination without reward shaping or a planner at inference.** At 5B pretraining steps it beat the warehouse 10B specialist on the expanded movement suite. It still struggled with four-robot traffic.
2. **The 5B weights accelerated warehouse learning.** At equal 1B warehouse training steps, warm-start throughput was 4.60 vs. 2.62 from scratch on a short matched fulfillment evaluation. Warehouse-only fine-tuning lost much of the coordination.
3. **Mixed fine-tuning retained much more head-on recovery with similar warehouse throughput.** The selected Prior Mixed checkpoint beat the 10B specialist on 9 of 10 full-benchmark groups, scoring 1.569 vs. 1.081 (+45%).
4. **Follower is still stronger on sustained routing.** After cancellation, the recovered archive contained 95 of 100 scored runs. On those exact matched cases, Follower scored 2.782 vs. Prior Mixed 1.560. The 192-robot group did finish all ten seeds: 4.244 vs. 4.176, with a much better rolling p10 for Follower. The short 192-robot comparison ranked them the other way. Do not claim a leaderboard win over Follower.
5. **More mixed fine-tuning was not uniformly better.** The final 3B checkpoint scored 1.479 on the full suite, below Prior Mixed 1.569, even though several smaller groups improved.

## Policies and training

- **Original warehouse 1B:** warehouse-only from scratch; historical baseline. **Warehouse 10B:** specialist from scratch, lower-LR rerun, cosine `3e-4` to `5e-5`; the initial high-LR attempt was rejected. Prior conversations diagnosed real swings but did not isolate their cause. The specialist remains the historical warehouse policy comparator, not the best policy on the new suite.
- **Original foundation 1B:** 25% open, 50% two-cell mazes, 25% one-cell mazes; no shaping. Does not reliably pass or yield.
- **Adaptive foundation:** 25% open worlds held fixed; the remaining worlds resample six families (1-, 2-, 3-cell corridors, each lower/higher loop density). Dimensions vary across worlds, 28–36 cells per axis in the frozen recipe. Fresh maps, starts, and goals at reset. Each adaptive world weights positive fast-minus-slow moving-average change in arrivals per robot within each family, with 20% uniform exploration and initial coverage of all families. This is learning-progress sampling, **not** sampling by raw return. It is not a controlled ablation against the exact same six-family distribution with a uniform sampler.
- **Foundation PPO recipe:** shared PufferNet, 128 hidden, 2 recurrent layers, 4,096 agents per rollout batch, 64 robots per world, 128-tick rollout = 524,288 agent steps, minibatch 32,768, replay ratio 1.0, async two buffers, `gamma=.995`, GAE `.97`, clip `.1`, entropy `.003`, grad norm `1.0`, constant LR `1e-4`, seed 73. Soft collisions, lifelong goal reassignment, `+1` per arrival only, 256-tick episodes. Local observations: nearby obstacles, occupancy, and goal direction; actions: four cardinal steps or wait. No expert labels, search policy, or shaping in the adaptive runs. Source and exact commands are archived under the individual build directories.
- **Warehouse transfer:** identical PPO recipe in both arms, fresh optimizers, 48×32 procedural warehouses, 128 robots/world. Warm starts from 5B foundation; scratch starts random. Exact warm weights verified before PPO. Both arms trained 1,000,341,504 warehouse steps.
- **Prior Mixed:** same 5B initialization, 75% warehouse + 25% general practice by agent steps (each buffer: 1,536 warehouse, 128 open, 384 adaptive maze agents). Full run: 1,333,788,672 total fine-tuning steps, of which 1,000,341,504 warehouse. Selected checkpoint: **1,275,068,416 fine-tune steps / 956,301,312 warehouse steps**. Of 40 checkpoints, 19 met the gate: ≥90/96 clear completions and ≥132/384 combined coordination successes. Selected highest preview throughput among those; final checkpoint missed the gate by five. This is checkpoint selection on some of the same benchmark cases, not a fully untouched test set.
- **Mixed 3B:** fresh run from the same 5B weights, same mix and settings, only step budget changed. Final at **3,000,500,224 total fine-tune steps**, about 2.25B warehouse + 0.75B practice. Still 256-tick training episodes. A 512-tick training comparison was proposed, not run.
- **Follower:** released Skrynnik et al. [Learn to Follow](https://arxiv.org/abs/2310.01207), a hybrid: map-aware per-agent A* with static/dynamic costs plus a local PPO policy. Not the same information or compute budget as the learned-only policies. In the new benchmark it acts through the **same native C simulator**; neural inference ran on RTX 3090, planner on host CPU. The earlier shelf-face Follower rerun used upstream Python Pogema, not the same engine.

## Benchmarks: do not mix these protocols

- **Our warehouse benchmark (`education`):** 10 groups, ten seeded instances per group, 5,000 ticks per instance with no mid-run reset, max 192 robots. Published RHCR fulfillment map (33×46, including a 192-robot extension using all designated starts) and Zhang home-location and workstation layouts. Starts/goals are matched within each case; workstations alternate with shelf targets. Same native dynamics and soft collisions. Other published sortation and competition maps are optional `all`, not in the headline score. Provenance: [RHCR paper, Fig. 3](https://arxiv.org/html/2005.07371#S4.F3), [Zhang layout study](https://arxiv.org/html/2305.06436v3/), [benchmark README](benchmark/README.md).
- **Headline score:** per rollout, fleet arrivals / ticks. Average within each layout/fleet group, then average the 10 group means equally. No normalization to real-world throughput. **Rolling p10:** 10th percentile of 32-tick rolling arrival rates after warm-up, then group/macro mean. **Overdue robot-time:** fraction of robot-ticks with current goal age >256 ticks, including unfinished goals. Lower is better. These are separate metrics, not a composite.
- **Short preview:** same benchmark runner, three matched seeds per group, only 512 ticks. Useful early signal, not the headline. In particular the 192-robot case reverses relative to Follower when the runs are extended.
- **External POGEMA:** historical `wfi_warehouse`, different destination stream, 256 ticks. Do not equate it with our benchmark or infer warehouse-wide performance from it.
- **Movement probes:** short, controlled starts/goals; no lifelong throughput interpretation. Original probes: 32 samples per fixed fixture, 64 ticks. Expanded suite: six families, 12 rotated/varied instances × 8 policy samples per family, 96 ticks, 576 runs per policy. Success requires all tasked robots to finish; the parked robot is stationary and unscored. Eight policy draws do not make a map variant eight independent layouts.

## Warehouse benchmark results

### Complete 100-instance score (5,000 ticks)

| Policy | Mean arrivals/tick ↑ | Rolling p10 ↑ | Overdue robot-time ↓ |
|---|---:|---:|---:|
| Prior Mixed | 1.56893 | 1.13144 | 38.920% |
| Mixed 3B | 1.47880 | 1.02844 | 41.767% |
| Warehouse 10B | 1.08136 | 0.58562 | 58.663% |
| Follower | Incomplete | Incomplete | Incomplete |

### Exact 95 matched instances including Follower (5,000 ticks)

The 3090 job was stopped by request. The archive has **95 scored cases**, missing only RHCR fulfillment **140 robots, seeds 5–9**. Exclude the CUDA smoke cases and incidental 200-robot workstation cases. Recompute **every** policy on the same 95 keys, keep equal weight per group; one group has five seeds and the other nine have ten. This is a matched subset score, not a complete official score for Follower.

| Policy | Mean arrivals/tick ↑ | Rolling p10 ↑ | Overdue robot-time ↓ |
|---|---:|---:|---:|
| Follower | 2.78160 | 2.50188 | 0.242% |
| Prior Mixed | 1.56030 | 1.10237 | 38.985% |
| Mixed 3B | 1.48660 | 1.04469 | 41.637% |
| Warehouse 10B | 1.09865 | 0.64563 | 58.290% |

### Long benchmark by group, mean arrivals/tick

All rows use ten matched seeds **except 140 robots**, which shows the common five-seed subset including Follower. On the full ten seeds at 140, Prior Mixed / Mixed 3B / Warehouse 10B scored **3.77576 / 3.98114 / 3.17276**.

| Layout | Robots | Prior Mixed | Mixed 3B | Warehouse 10B | Follower |
|---|---:|---:|---:|---:|---:|
| Fulfillment | 60 | 1.873 | 1.944 | 1.968 | 1.968 |
| Fulfillment | 100 | 2.949 | 3.085 | 2.922 | 2.840 |
| Fulfillment | 140 | 3.689 | 4.059 | 3.346 | 3.537 |
| Fulfillment | 192 | 4.176 | 2.689 | 2.286 | 4.244 |
| Home conventional | 40 | 0.408 | 0.442 | 0.173 | 2.311 |
| Home conventional | 88 | 0.168 | 0.269 | 0.043 | 2.327 |
| Home optimized | 40 | 0.273 | 0.363 | 0.014 | 2.547 |
| Home optimized | 88 | 0.210 | 0.247 | 0.022 | 2.977 |
| Workstation conventional | 100 | 0.582 | 0.553 | 0.206 | 2.486 |
| Workstation optimized | 100 | 1.275 | 1.216 | 0.005 | 2.579 |

### 192-robot fulfillment: the horizon changes the ranking

| 5,000 ticks, ten matched seeds | Arrivals/tick | Rolling p10 | Overdue robot-time |
|---|---:|---:|---:|
| Follower | 4.244 | 3.891 | 0.001% |
| Prior Mixed | 4.176 | 2.874 | 1.735% |
| Mixed 3B | 2.689 | 1.441 | 32.749% |
| Warehouse 10B | 2.286 | 0.056 | 46.535% |

| 512 ticks, three matched seeds | Arrivals/tick | Rolling p10 | Overdue robot-time |
|---|---:|---:|---:|
| Prior Mixed | 4.667 | 4.292 | 0.0% |
| Warehouse 10B | 4.480 | 4.165 | 0.475% |
| Follower | 4.133 | 3.925 | 0.0% |

Prior Mixed was +12.9% versus Follower on the short preview, but Follower was +1.6% on mean throughput and much stronger on slow windows over 5,000 ticks. Sample counts also changed; do not treat the two rows as a controlled horizon ablation. A reset clearing a jam is a plausible explanation for optimism on short runs, not a proven cause. Across all ten short-preview groups, Prior Mixed averaged **2.0662** vs. 10B **1.5296**.

## Training and movement results

### Failed reward and curriculum experiments

All 1B arms used the same PPO settings and initial seed. Movement is success out of 32; warehouse is 192 robots, three seeds, 512 ticks.

| Experiment | Clear | Parked bypass | Both head-on | Warehouse arrivals/tick | Overdue |
|---|---:|---:|---:|---:|---:|
| Original foundation | 32 | 0 | 0 | 1.4023 | 11.24% |
| Rejected occupied move, −0.01 | 32 | 3 | 0 | 1.4212 | 11.73% |
| Fixed passing rooms + precomputed route shaping | 32 | 31 | 31 | 0.7031 | 15.26% |
| Local detour shaping, original layouts | 32 | 2 | 1 | 1.4232 | 10.88% |
| Fixed short passing curriculum, arrival reward only | 25 | 7 | 12 | 0.1165 | 43.03% |
| Adaptive curriculum, arrival reward only | 32 | 0 | 3 | 1.5026 | 6.03% |

The penalty reduced tracked-robot rejected moves in the head-on probe from 59.16 to 27.19, but increased waits from 1.72 to 13.06. Local detour shaping got the tracked robot through 32/32 head-on cases but both finished just 1/32. The passing-room shaping arm changed **both layout and reward**, so it cannot identify either effect alone. In frozen-checkpoint replays, short practice lanes at 15.6% of steps accounted for **71.8%** of discounted return for the original checkpoint, **91.9%** at curriculum 100M, and **98.4%** at curriculum 1B. Even 3.1% exposure produced **90.0%** of return at curriculum 1B. This measures discounted return from reset (`gamma=.995`), not PPO gradient contribution or causation.

### Adaptive 5B progression on original fixtures

One training seed. 50 checkpoints evaluated every ~100M steps, same 32 samples per fixture. Earlier ~1B/2B separate runs are documented in the notes; table below is from the **5B run**.

| Checkpoint | Clear 8-cell route ticks | Parked bypass /32 | Both head-on /32 | Tracked head-on rejections/trial |
|---|---:|---:|---:|---:|
| ~1B | 9.44 | 0 | 1 | 19.69 |
| ~2B | 10.00 | 17 | 20 | 7.13 |
| ~2.5B | 10.00 | 27 | 25 | 2.44 |
| ~3B | 10.00 | 32 | 32 | 6.75 |
| ~4B | 10.00 | 32 | 31 | 15.81 |
| 5B | 10.00 | 32 | 32 | 7.09 |
| Warehouse 10B | 8.06 | 0 | 0 | 61.00 |

Parked bypass reached 32/32 at 2.70B and held through 5B. Head-on first hit 32/32 at 2.80B, fluctuated later. Progress was not monotonic: at 0.50B, parked bypass was 26/32 and head-on 22/32 before regression near 1B. On the separate 2B run, ~1B → 2B was 0→17/32 bypass and 1→22/32 head-on.

### Expanded movement suite

| Scenario | Adaptive 3B | Adaptive 5B | Warehouse 10B | Warehouse-only FT 1B | Prior Mixed | Mixed 3B final |
|---|---:|---:|---:|---:|---:|---:|
| Clear | 96 | 96 | 91 | 96 | 96 | 96 |
| Off-axis opening | 95 | 96 | 24 | 61 | 93 | 96 |
| Parked bypass | 49 | 63 | 0 | 27 | 36 | 39 |
| Head-on bay | 51 | 67 | 0 | 2 | 56 | 59 |
| Four-way crossing | 11 | 19 | 0 | 0 | 16 | 15 |
| Two-lane merge | 12 | 16 | 0 | 24 | 24 | 33 |

All counts out of 96. Adaptive 3B/5B are **pretraining** checkpoints; Mixed 3B is **3B additional fine-tuning** from 5B. Never label both simply “3B”. At equal 1B warehouse steps, compare warehouse-only to **final 1B warehouse Mixed** (not the selected 956M checkpoint): arrivals/tick 4.604 vs. 4.567; movement `[96,61,27,2,0,24]` vs. `[96,95,32,60,10,25]`. Mixed 3B progression at ~1B/~2B/3B **total fine-tune steps**: bypass 37/45/39, head-on 61/73/59, crossing 17/20/15, merge 23/24/33; all 96 clear. Final 3B was not best on every skill.

### Warehouse transfer learning curve

| Warehouse steps | Warm from adaptive 5B | Matched scratch |
|---|---:|---:|
| 0 | 2.248 | — |
| ~100M | 3.883 | 0.020 |
| ~500M | 3.282 | 0.898 |
| 1B | 4.604 | 2.621 |

Same three 192-robot fulfillment instances, 512 ticks. Warm +76% at equal warehouse steps, with 6B total training including pretraining. Warm original-probe head-on fell 32→3→6/32 at 0/100M/1B; parked bypass 32→26→0/32. Warm clear route improved 10→8 ticks. A better initialization is not the same as retention or equal total compute.

## Historical external comparisons (appendix only)

On the standard POGEMA warehouse workload, original warehouse 1B scored **2.11 / 2.60** at 128/192 robots; Follower’s published numbers were **3.15 / 3.94**. Original ranked second of 11 at 192, fifth at 128 by mean; other methods were not matched reruns. Warehouse 10B full official evaluation: **0.537, 1.134, 1.718, 2.211, 2.608, 2.838** at 32/64/96/128/160/192, 384 rollouts per fleet size. The earlier alternate shelf-face test scored **4.52** for 10B vs. **4.01** for Follower (six 192-robot cases, 256 ticks; different simulator implementations). Do not combine these numbers with either our long suite or the short 512-tick preview.

## Presentation structure and assets

1. Define the control problem with a grid diagram. Show warehouse layouts (RHCR Fig. 3a and Zhang conventional vs. optimized) and a native maze screenshot from `build/pogema-maze-previews/`.
2. Show what failed: penalty reduced pushing without solving passing; hand-built short practice lanes dominated return; simple arrival reward stayed intact in the best pretraining run.
3. Show adaptive sampler and 5B progression, then the expanded movement table. Emphasize gains on unfamiliar variants, but four-robot success is limited.
4. Show the matched warm-vs-scratch learning curve, then the warehouse-only vs. mixed retention trade-off.
5. Show the full 100-instance **our-policy** scorecard and the **95 matched** Follower comparison separately. Highlight 192-robot short-vs-long divergence and rolling p10, not just the headline. Closing takeaway: learned local movement transfers; the hybrid planner remains a stronger long-horizon comparator overall.

Use single training-seed language throughout. Do not manufacture error bars (raw paired rows support a future paired bootstrap; no CI is reported here). Do not imply the sampling protocol is proven better than uniform, the 5B policy beats every planner, or any result predicts real warehouse throughput. [PRIMAL2](https://arxiv.org/abs/2010.08184) and [SCRIMP](https://arxiv.org/abs/2303.00605) combine RL and expert imitation; they are related work, not our measured comparators.

## Source of truth / paths

- [All experiment notes](experiments/), [benchmark rules and pinned map sources](benchmark/README.md), [objective discussion](DESC.md).
- [Prior Mixed full by-group metrics](build/pogema-warehouse-retention/education-full-summary.csv); exact rollout files `education-full-mixed.csv`, `education-full-10b.csv`, `education-preview-*.csv` in the same folder. `summary.csv` there covers all 40 retention checkpoints.
- [Mixed 3B full rows](build/pogema-warehouse-retention-3b/education-full.csv), `movement-{1,2,3}.csv`, `preview-{1,2,3}.csv` in that directory.
- [Follower stopped archive](build/pogema-follower-full/follower-stopped.tar.gz): per-layout CSVs under `results/`. Exclude `smoke.csv` and robots >192; match by `(layout, agents, seed, ticks)`. [Short Follower 192 rows](build/warehouse-benchmark/follower-192.csv).
- [5B movement curve](build/pogema-foundation-progress-5b/movement.csv), [expanded movement raw rows and fixture source](build/pogema-movement-expanded/), [paired warehouse fine-tuning outputs](build/pogema-warehouse-transfer/).
- [External POGEMA original baseline note](experiments/2026-12-08-pogema-warehouse-baseline.md) and [10B milestone benchmark](build/warehouse-scale-10b/benchmark-lowlr-summary.json).

Build results are local artifacts, not necessarily tracked in Git. Give the presentation agent this file and access to the working tree; it should not need Gmail or access to any GPU rental.

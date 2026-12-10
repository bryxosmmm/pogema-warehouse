# MAPF research ideas

Status: candidate questions, not established novelty claims. Build the native
MAPF foundations, gather observations, add ideas here, then choose a direction.
No paper premise has been selected.

## 1. Learned traffic protocols and convention compatibility

**Question:** Can locally observing agents discover stable, adaptive traffic
protocols without being given explicit conventions?

Example: opposing queues at a long single-cell tunnel whose entrances cannot
observe one another. Useful behavior could include directional batches,
turn-taking, demand adaptation, and avoidance of starvation.

**Key experiment:** train populations independently, then mix them. Determine
whether coordination is compatible across populations or depends on a shared
training convention.

Measure throughput, waiting-time tails, starvation, directional batch lengths,
and cross-play degradation. Separate genuinely adaptive conventions from fixed
rules that happen to fit training demand.

**Novelty risk:** emergent conventions and cross-play are established MARL topics;
PRIMAL2 already studies corridor conventions. The specific MAPF contribution
requires a literature check and an explanatory result.

## 2. Communication versus information carried by movement

**Question:** When can physical interaction supply enough information for
coordination, and when does explicit communication provide a capability that
memory and additional training cannot replace?

Example: retreating from a tunnel entrance may both clear space and signal
intent. Distinguish those effects rather than assuming every useful movement
is communication.

**Key experiment:** construct paired situations with hidden opposing demand and
controlled local observation histories. Compare local policies, additional
memory, low-bandwidth messages, and selected remote-demand information.

An information-theoretic foothold: identical observation histories cannot always
support different situation-specific optimal decisions. Such a limitation is
about available information, not merely optimizer quality. This does not imply
that every tested coordination failure is information-theoretically unavoidable.

Measure completion/throughput, delay, message cost, and performance gaps under
controlled information access.

**Trade-off:** stronger explanatory potential, but difficult to isolate signaling
from the physical benefit of the action. Communication and partial-observability
prior work must be checked before claiming novelty.

## 3. Composition of local coordination into global traffic stability

**Question:** When do learned local coordination conventions compose, and when
do individually competent interactions produce global deadlock?

Example: a policy handles one bottleneck reliably, but several connected
bottlenecks form cyclic waiting dependencies and exhaust downstream space.
Preserve local junction geometry while changing the network of dependencies.

**Key experiment:** first establish reliable navigation and isolated-interaction
competence. Then connect familiar components into held-out networks and vary
traffic demand. Investigate lookahead, downstream-capacity information,
convention compatibility, and admission of traffic into congested regions.

Measure network completion/throughput, persistent deadlock, queue spillback,
starvation, and degradation from isolated components to composed networks.


**Novelty risk:** network deadlock, traffic regulation, robustness, and compositional
generalization have substantial prior work. Need a precise learned-MAPF finding,
not new terminology for a known phenomenon.

## 4. Self-repairing coordination under network changes

**Question:** Can decentralized MAPF policies learn coordination that repairs
itself when the traffic network changes?

Inspired by the Michael Levin discussion as a conceptual lens, not a biological
claim. Distinguish a population following familiar reactions from a collective
that restores useful traffic flow after a disturbance.

**Key experiment:** perturb an operating network by blocking a corridor,
reversing demand, joining networks, mixing independently trained populations,
or introducing a stopped agent. Keep policy weights fixed during recovery to
separate behavioral adaptation from retraining.

Measure recovery time, throughput loss during recovery, residual performance
loss, persistent deadlock, and starvation. Compare against unperturbed controls
and policies trained with and without disturbances.

**Trade-off:** lifelong MAPF exposes sustained regulation and recovery more
clearly than disappear-at-goal episodes. This would explicitly change the task
from our completed training runs. Disturbances must preserve a feasible route
to recovery; impossible disconnections are not evidence of policy failure.

**Novelty risk:** robust MAPF, fault recovery, adaptive traffic control, and
multi-agent resilience are established areas. Need a specific mechanism or
empirical finding, not a biological analogy or a generic robustness claim.

## Side-idea box: topology-aware coordination cost

**Status:** parked brainstorm; not a selected paper direction or novelty claim.

**Question:** Can a decentralized policy approach the unavoidable coordination
cost across bottleneck structures, and what explains its remaining excess cost?

Classify native four-neighbor wall/floor maps by bridges, articulation points,
biconnected regions, dead ends, passing pockets, and hierarchical modules.
Pair structure with start-goal traffic demand; topology alone does not determine
the optimal MAPF solution.

For fully completed episodes, let d_i be each agent's shortest-path distance
through walls while ignoring other agents, and T_i its arrival time.
Sum-of-costs minus sum_i d_i measures coordination overhead, but includes
necessary waiting and detours as well as policy mistakes.

**Measurement idea:** strengthen independent-distance lower bounds using
bottleneck crossing demand, capacity, and earliest arrival constraints. For a
cost C and a proven lower bound L > 0, report (C - L) / L as bound-relative
excess. This is not an exact optimality gap unless L equals the optimum.
Bounds must match our priority-update and goal semantics; do not add overlapping
delay bounds without proving that they avoid double-counting.

**First experiment:** two regions joined by a controlled bottleneck. Vary
crossing demand and direction balance; obtain exact optima on tractable
instances under the same semantics. Compare necessary overhead with policy
overhead, then investigate hierarchical maps.

**Trade-offs and safeguards:** cheap bounds may be loose; tight bounds and exact
solvers cost computation. Report completion rate alongside completed-instance
costs to avoid success-only selection bias. Keep makespan and sum-of-costs as
primary objectives; start with evaluation, not a new reward. Penalizing
bottleneck occupancy or distance-increasing moves can punish useful yielding.

**Novelty risk:** MAPF lower bounds, congestion analysis, and optimality-gap
evaluation already exist. A contribution would need a specific valid bound,
mechanism, or finding about unavoidable versus avoidable coordination cost.
Starting reference: https://arxiv.org/abs/2503.03779

## Foundations and interpretation constraints

- Keep task semantics, observability, and communication privileges explicit.
- Treat topology and demand generation as experimental instruments, not the
  entire research contribution.
- Our 10B policy performs well on the default random-map task, but fails many
  structured routes even alone. Those failures cannot establish a pure
  coordination or composition limitation.
- Connected maps and individually reachable goals do not certify joint MAPF
  feasibility or feasibility within a deadline.
- Previously inspected topology seeds 42, 43, and 44 are development cases,
  not untouched final tests.
- No choice among these candidates yet; collect evidence while building.

## Prior-work starting points

- PRIMAL2, corridor conventions and structured-map learning:
  https://arxiv.org/html/2010.08184v3
- Map Connectivity and Empirical Hardness, ICAPS 2024:
  https://ojs.aaai.org/index.php/ICAPS/article/view/31508
- QD-MAPPER, automatic MAPF benchmark-map generation:
  https://arxiv.org/html/2409.06888
- Empirical Hardness in MAPF, AAMAS 2025 Blue Sky:
  https://idm-lab.org/bib/abstracts/papers/aamas25.pdf

## TAME: current-system evidence assessment (2026-10-28)

Status: evidence inventory, not a claim that a collective Self exists or is
absent. Distinguish implemented capacity, observed behavior, and interpretation.
Behavioral results below concern the original 10B checkpoint, not the later
Protein-tuned policy.

### Framework and practical research direction

TAME identifies goal pursuit, ownership of compound memories, and a locus of
reward/punishment and credit assignment at a scale beyond individual components
as basic hallmarks of a Self. It emphasizes graded capacities, persistence under
perturbation, plasticity across starting conditions, nested/overlapping Selves,
and a cognitive light cone defined by the scope of goals, not sensory radius.
These are proposed conceptual tools, not a universally accepted diagnostic.

Source: Michael Levin, TAME (2022), especially Table 1, “Specific Conceptual
Components…”, Figure 4, Box 1, and the glossary:
https://doi.org/10.3389/fnsys.2022.768201

Working engineering goal: improve the wall-clock efficiency and robustness of
decentralized PPO for MAPF through TAME-inspired coordination design. Keep PPO
as the baseline optimizer; a new optimizer or a claim of consciousness is not
required. Fast PufferLib experience generation does not itself establish that
PPO beats competing methods in time to a specified held-out quality target.

### What the current policy and environment implement

- Shared policy weights, separate per-agent recurrent state: two 128-unit
  MinGRU layers in the original checkpoint. Shared weights are not shared
  runtime memories.
- Default observations: local obstacles, local agent occupancy, and the
  observing agent's own goal clipped to the observation window.
- No explicit messages, other-agent goals, intended actions, rewards, shared
  recurrent state, or cross-agent neural attention in this policy.
- Physical movement and occupancy provide a real interaction channel.
- Original training: 32x32 random maps, 16 agents, density 0.3, horizon 256,
  priority collisions, disappear on arrival. Each agent receives +1 for its
  own arrival. Logged team success is not a team training reward.
- The environment also implements stay-at-goal joint completion rewards and
  lifelong goal reassignment. Availability does not mean the original policy
  was trained in those modes.

Evidence: `ocean/pogema/pogema.h` (`pogema_observe`, `pogema_step`),
`src/puffercpu.c` (MinGRU and PufferNet), and
`build/vast/pogema-10b/logs/pogema/pogema_10b_3090.ini`.
The `build/` evidence paths are local experiment artifacts, not committed data.

### Assessment against TAME

| Aspect | Current evidence | Remaining distinction |
| --- | --- | --- |
| Goal pursuit | Individual navigation and joint completion | Joint success alone does not establish a separate collective goal |
| Persistence/plasticity | Some successful responses survive interventions; others fail sharply | Robust collective compensation has not been established |
| Memory | Per-agent recurrence; history causally changes action probabilities | Collective ownership or transmission of memory is untested |
| Reward/credit | Individual arrival rewards in original training | No demonstrated collective credit-assignment process |
| Integration | Partner visibility causally affects selected successful interactions | A larger regulatory unit has not been identified |
| Cognitive light cone | Not measured | Observation radius, discount factor, and number of agents are not measurements of goal scope |
| Continuity through turnover | Individual memory resets are possible | No test of collective organization surviving gradual turnover |
| Persuadability | A brief action intervention can redirect an encounter | No demonstrated persistent convention or collective setpoint change |

### Pocket interaction: causal evidence and limits

Checkpoint:
`build/vast/pogema-10b/checkpoints/pogema/pogema_10b_3090/0000010000007168.bin`

SHA256: `44c34c6e368121de8e81fb6dd55cfb0e97d3ebedcd80d9a46d6f0977100caf4a`.

Results: `build/coordination/ablation/results.json`, including follow-up;
12,800 native C rollouts in total, without retraining.

| Intervention | Both agents finish |
| --- | ---: |
| Original encounter, fresh start | 2/1024 |
| Force A to wait for the first step, then release | 128/128 |
| Force B to wait for the first step, then release | 0/128 |
| Continue selected successful history at step 4 | 128/128 |
| Same continuation, reset both recurrent memories once | 115/128 |
| Same continuation, reset recurrent memories every step | 103/128 |
| Same continuation, continuously hide partner occupancy | 0/128 |
| Same continuation, hide partner throughout prior replay, restore current visibility | 128/128 |

Continuation rows are conditional on a selected successful history, not
fresh-start performance. Hidden-history replay forces the reference actions
to match its physical trajectory.

Interpretation:

- Partner information causally matters in this encounter. Hiding it makes
  observations inconsistent with physical occupancy; this is not proof of
  intentional signaling.
- Recurrent state contributes, but does not explain all successful coordination.
  Detailed prior partner-visible exchange is not necessary in the tested
  continuation.
- A one-step intervention can unlock an otherwise rarely reached successful
  response. It also changes encounter timing/positions; it does not demonstrate
  implantation of a lasting convention.
- Strong phase, geometry, and collision-order sensitivity limit generalization.
  Closing the sole pocket remains solvable under disappearance and the spare
  corridor end cells; failure there must not be labeled an impossible task.
- Best-supported description: learned local interaction-dependent coordination,
  modulated by temporal context. Robust negotiation, collective memory, and
  population-level goal regulation remain unestablished.

### Research implication and candidate next question

We have competent local agents, memory, and causal environmental coupling.
We have not established a population maintaining a collective condition through
corrective activity, rather than agents responding to one another while pursuing
their own destinations. Absence of that evidence is not evidence of absence.

Candidate engineering hypothesis, not an established result: locally exposing
other agents' unmet progress or congestion could support compensatory behavior.
Compare against ordinary useful-information explanations, fixed heuristics,
capacity/information controls, and the unchanged PPO baseline. Communication
adds inference cost and changes information assumptions; report both.

An alternative mechanistic question is whether the same frozen policy can
support different persistent coordination regimes under matched external
conditions. Establish those regimes before claiming collective memory, then
test memory resets, spatial continuity, turnover, and recovery. Persistence
alone is insufficient: even a traffic jam can survive component turnover.

Success for the MAPF paper means measured quality, time-to-quality, or robustness
improvements on held-out conditions, not merely a more evocative interpretation.

## Weight-space programming: targeted pocket repair (2026-11-03)

Inspired by https://rikiyat.github.io/blog/weight-space-programming/.
Completed a local checkpoint-edit experiment, not retraining or a new policy
architecture. Original checkpoint remains unchanged.

- Edited checkpoint: `build/weightspace/pocket-yield.bin`.
- Reproduction: `build/weightspace/edit_weights.py`; native C inference/dynamics
  probe: `build/weightspace/probe.c`; evaluation: `build/weightspace/evaluate.py`.
- Results, hashes and exact counts: `build/weightspace/results.json`, `edit.json`.
  These are local ignored experiment artifacts.
- Reused two channels per layer to implement a local narrow-corridor/pocket
  detector and raise the wait logit by about 18 when it fires. The right-moving
  agent waits initially; the existing policy then handles passage through the
  pocket. No global coordinates, agent IDs, runtime rules, or action overrides
  are added during evaluation.
- Changed 3,784/145,536 weights (about 2.60%). This is a handcrafted corrective
  circuit, not discovery of an existing learned cooperation circuit.
- Several edits/placements were tried using exploratory rollout feedback.
  It is not a zero-shot or weights-only interpretation result. The final
  evaluation used fresh seed offset 900000 after freezing the edit.

| Held-out case | Original both-finish | Edited both-finish |
| --- | ---: | ---: |
| Target pocket swap | 3/1024 | 1022/1024 |
| Same geometry, swapped IDs | 128/128 | 128/128 |
| Rotated 90 degrees | 126/128 | 87/128 |
| Pocket shifted right | 128/128 | 94/128 |
| Pocket below | 0/128 | 0/128 |
| Wide corridor | 128/128 | 128/128 |
| Random 32x32, 16 agents | 117/128 | 88/128 |

Causal control: retaining the repurposed channels but disabling the new
wait-logit branch gives 0/128 target completions. Native activation checks
confirm the detector fires initially for A and is off for B and A's next step.

Conclusion: direct weight programming can repair this specific encounter, but
the edit causes significant collateral regressions. It is an experimental
map-specific checkpoint, not a replacement for the original general policy.
Critic weights are unchanged but their input features change; do not assume
the checkpoint is suitable for resumed training. No full benchmark was run.

## Weight-space programming: multi-map goal retention (2026-11-03)

Completed a second experiment, starting from the unchanged original 10B policy,
not the pocket-specific checkpoint. Objective: improve one-shot MAPF on a small
benchmark subset using only direct weight edits and rollout feedback.

Protocol:

- Deterministically selected 24 tuning tasks and 24 held-out tasks from the
  existing official benchmark export: four per family (random, mazes, warehouse,
  city, puzzles, single-agent pathfinding) per split.
- Maps are disjoint across splits except warehouse, whose benchmark has only
  one layout; warehouse holds out assignments. Populations are deliberately
  limited: random/maze 8–32, warehouse 32, city 64, puzzles 4, pathfinding 1.
- Used unchanged soft collisions, stay-at-goal mode, task horizons, native C
  observations, transitions and categorical policy sampling. No action override.
- Tried goal-center encoder steering, actor-weight temperature scaling, and an
  explicitly programmed goal-retention circuit, plus combinations. Screened
  candidates on tuning tasks; compared five finalists over 12 draws/task.
- Froze the selected checkpoint/hash in `selection.json` before evaluating the
  held-out tasks, using 12 new draws/task (288 rollouts/policy).
- Tuning tasks are now development data. Held-out here means held out from
  this edit selection, not historically uninspected benchmark data. This is
  not a full benchmark or SOTA result.

Mechanism: reused channels 57/70 in the first layer and 82/31 in the second to
compute an own-goal predicate and add about 12 to the wait logit when at goal.
No optimizer, gradient updates, architecture change, or external runtime rule.
Modified 3,784/145,536 weights (2.60%). Original checkpoint remains untouched.
This is an engineered transfer repair, not newly learned collective agency.

| Held-out result (family-balanced) | Original | Selected circuit |
| --- | ---: | ---: |
| Whole-team success CSR | 18.75% | 34.375% |
| Terminal agent success ISR | 67.354% | 82.404% |

Controls: actor-logit scaling alone gives CSR 20.486%, ISR 73.879%; keeping all
channel repurposing but disabling the wait branch gives CSR 19.444%, ISR 67.442%.
Observed departure rate from an occupied goal falls from 21.34% to 0.509% of
goal-occupied decisions. Goal departures are physical departures, not attempted
actions. These controls support goal retention as the improvement mechanism.

| Held-out family CSR | Original | Selected circuit |
| --- | ---: | ---: |
| Random | 16.67% | 22.92% |
| Mazes | 0% | 35.42% |
| Warehouse | 0% | 47.92% |
| City | 0% | 8.33% |
| Puzzles | 27.08% | 33.33% |
| Single-agent pathfinding | 68.75% | 58.33% |

Trade-offs: not uniformly better. Single-agent navigation regresses; a separate
128-episode random disappearance control regresses from 118 to 109 team
completions. Repurposing channels changes pre-arrival computation, and stronger
goal retention can obstruct routes requiring a goal occupant to yield. Some
families also show reduced ever-arrival despite improved terminal occupancy.
Do not infer a lifelong improvement or suitability for resumed training.
Critic weights remain unchanged but their inputs change.

Task-stratified paired bootstrap (10,000 draws, resampling tasks within families
and retaining all repeated rollouts per task): CSR difference 95% interval
approximately +6.94 to +23.96 percentage points. Only four tasks/family: this
is conditional evidence for this small suite, not benchmark-wide uncertainty.

Artifacts (local, ignored `build/` paths):

- Selected model: `build/weightspace/general-goal-retention.bin`.
- SHA256: `4555e7f0633d9eeaf4dea185a6673eee6062eed7e1e823b495780e10155aef92`.
- Reproducible native evaluator: `build/weightspace/general.c`.
- Selection/orchestration and exact weight transform:
  `build/weightspace/general.py` (`circuit 2` reproduces the selected hash).
- Split, selection, per-task results and controls:
  `build/weightspace/general-run/manifest.json`, `selection.json`,
  `results.json`, `heldout.json`, `finalist-tune.json`.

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

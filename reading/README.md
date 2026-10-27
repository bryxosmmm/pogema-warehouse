# Reading list

Direction: emergent collective behavior in learned multi-agent systems, informed by Michael Levin's work. MAPF is our experimental substrate; biological analogies are motivation, not established equivalences.

Checked items are already read, as reported by the reader. Unchecked items are recommendations, not completed readings.

## Already read

- [x] **David Silver — Cooperative Pathfinding (AIIDE, 2005).**
  [Local PDF](cooperative-pathfinding-silver-2005.pdf).
  Cooperative A*, reservation tables, hierarchical heuristics, and windowed planning.
  Original download: `~/Downloads/magazine06-ojs,+AIIDE05-020.pdf`.

- [x] **Roni Stern et al. — Multi-Agent Pathfinding: Definitions, Variants, and Benchmarks (SoCS, 2019).**
  [Local PDF](mapf-definitions-stern-et-al-2019.pdf) · [Online paper](https://arxiv.org/abs/1906.08291).
  Conflict definitions, target behavior, objectives, and benchmark conventions.
  Original download: `~/Downloads/18341-78960-1-PB.pdf`.

- [x] **OpenAI — Spinning Up in Deep RL.**
  [Resource](https://spinningup.openai.com/en/latest/).
  RL foundations, policy gradients, actor–critic methods, and PPO. This is an educational resource, not a single paper. Read status does not imply completion of every exercise or implementation.

## Policy gradients → PPO: a separate reading path

Use this track alongside the collective-behavior sequence. Spinning Up remains marked as already read above; revisiting its PPO chapter is optional, not a reset of that status.

### 1. Intuition before the paper

- [ ] **Andrej Karpathy — Deep Reinforcement Learning: Pong from Pixels (2016).**
  [Article](https://karpathy.github.io/2016/05/31/rl/).
  An approachable explanation of stochastic policies, credit assignment, and why reward-weighted log-probability gradients can learn useful behavior. Read the policy-gradient explanation first; following or running the Python implementation is optional. This is basic policy-gradient training, not PPO, and its remarks about the field reflect 2016.

Optional bridge: revisit [OpenAI Spinning Up — PPO](https://spinningup.openai.com/en/latest/algorithms/ppo.html), focusing on advantages, the old/new action-probability ratio, and the clipped objective.

### 2. The original PPO paper

- [ ] **John Schulman, Filip Wolski, Prafulla Dhariwal, Alec Radford & Oleg Klimov — Proximal Policy Optimization Algorithms (2017).**
  [Paper](https://arxiv.org/abs/1707.06347) · [PDF](https://arxiv.org/pdf/1707.06347).

First pass: abstract and introduction, policy-gradient background, clipped surrogate objective, and Algorithm 1. Read the adaptive-KL alternative and detailed experiments on a second pass.

Questions to answer:
- Why can repeated optimization on one rollout batch cause problems?
- What do the probability ratio and advantage each contribute?
- Why does the objective take the minimum of clipped and unclipped terms?
- How does clipping behave differently for positive and negative advantages?
- What roles do the critic and entropy bonus play?

Boundary: clipping removes incentives for certain probability changes in the surrogate objective. It does not hard-bound the updated policy's probabilities or guarantee monotonic improvement.

### 3. Optional implementation rabbit hole

- [ ] **The 37 Implementation Details of Proximal Policy Optimization (ICLR Blog Track, 2022).**
  [Article](https://iclr-blog-track.github.io/2022/03/25/ppo-implementation-details/).
  Read after the original paper to connect the equations to practical training: rollout collection, advantage estimation, minibatching, initialization, and episode boundaries. Treat implementation choices as choices, not universal requirements. Save the recurrent-policy details for when relating the article to our MinGRU trainer.

## Core sequence

### 1. Growing Neural Cellular Automata

- [ ] **Alexander Mordvintsev, Ettore Randazzo, Eyvind Niklasson & Michael Levin — Growing Neural Cellular Automata (Distill, 2020).**
  [Interactive paper](https://distill.pub/2020/growing-ca/).
  Read online for animations and interactive damage experiments.

Start here: the most accessible computational bridge to Levin's ideas. A shared local update rule supports growth, persistence, and regeneration of a target pattern.

Read for:
- The information available to each cell and the location of persistent state.
- The distinction between reaching a configuration, maintaining it, and repairing it.
- Which regenerative abilities arise without damage-recovery training and which require it.

Boundary: the target pattern is explicitly supplied during training. Local organization emerges; the objective does not spontaneously emerge. This is differentiable cellular-automaton training, not a MAPF RL result.

Conventional typeset follow-up:

- [ ] **Alexander Mordvintsev, Ettore Randazzo & Craig Fouts — Growing Isotropic Neural Cellular Automata (2022).**
  [Local PDF](growing-isotropic-neural-cellular-automata-2022.pdf) · [Paper](https://arxiv.org/abs/2205.01681).
  Removes the original model's dependence on a fixed orientation and studies symmetry breaking through structured seeds or asynchronous updates with an invariant objective. This is a separate follow-up, not a typeset version of the 2020 Distill article; Michael Levin is not a coauthor of this follow-up.

### 2. TAME: the conceptual framework

- [ ] **Michael Levin — Technological Approach to Mind Everywhere: An Experimentally-Grounded Framework for Understanding Diverse Bodies and Minds (Frontiers in Systems Neuroscience, 2022).**
  [Local PDF](levin-2022-technological-approach-to-mind-everywhere.pdf) · [Online paper](https://doi.org/10.3389/fnsys.2022.768201).

Read for goal-directed behavior across substrates, nested competencies, and interventions that probe agency. Treat it as a perspective and research framework, not proof that every coordinated system constitutes a higher-level mind.

Question: what experiment would distinguish the proposed cognitive account from an ordinary feedback-control explanation?

First-pass route through the local TAME PDF (page numbers as printed in the paper):
- **Pages 2–4:** introduction, Table 1, and Figure 2. Identify the claims and the proposed intervention-based “axis of persuadability.”
- **Pages 10–12:** “Specific Conceptual Components…” and Figure 4. Focus on goals, memory, plasticity, persistence, and the proposed scale of an agent's goals—not merely its sensory range.
- **Box 1, page 12:** “Stress as the glue of agency.” Treat the proposed coupling of local errors into larger-scale corrective behavior as a hypothesis to operationalize, not an established explanation for our agents.
- **Pages 14–17:** “Goal-Directed Activity in Morphogenesis,” “Pattern Memory,” “Multi-Scale Competency of Growth and Form,” and Figures 6–7. Follow the evidence for varying routes to a maintained target, persistent hidden state, and interventions that change subsequent behavior.

On this pass, skim the intervening biological background and leave the broader evolutionary/consciousness discussion for later. Separate the observations from Levin's interpretation and from possible MAPF analogies.

### 3. An actual biological intervention

- [ ] **Fallon Durant et al. — Long-Term, Stochastic Editing of Regenerative Anatomy via Targeting Endogenous Bioelectric Gradients (Biophysical Journal, 2017).**
  [Open-access paper](https://pmc.ncbi.nlm.nih.gov/articles/PMC5443973/).

Read the figures, results, and controls first; laboratory protocol details can wait. Temporary bioelectric perturbations change subsequent planarian regeneration, including hidden altered states in animals with apparently normal anatomy.

Read for temporary interventions with persistent consequences, repeated perturbations that reveal latent differences, and reversal experiments supporting a causal role for the manipulated state.

Boundary: borrow the experimental logic, not an unsupported equivalence between neural-network recurrent state and biological bioelectric memory.

### 4. Emergence in reinforcement learning

- [ ] **Bowen Baker et al. — Emergent Tool Use From Multi-Agent Autocurricula (2019 preprint; ICLR, 2020).**
  [Paper](https://arxiv.org/abs/1909.07528).

Hide-and-seek agents develop successive strategies involving shelters, ramps, and counter-strategies.

Read for directly rewarded versus instrumental behaviors, agent-generated learning challenges, transfer/capability evaluation beyond videos, and the behavioral opportunities supplied by environment design.

Boundary: evidence of learned emergent strategies does not by itself establish organism-like cognition.

### 5. Learned conventions and unfamiliar partners

- [ ] **Hengyuan Hu, Adam Lerer, Alex Peysakhovich & Jakob Foerster — “Other-Play” for Zero-Shot Coordination (ICML, 2020).**
  [Paper](https://proceedings.mlr.press/v119/hu20a.html).

Read for self-play versus cross-play, partner-specific conventions, and symmetry-based training for coordination with unfamiliar partners. Useful experimental perspective for replacing or mixing components of a collective.

Boundary: the principal experiments concern Hanabi, not MAPF. Transfer the concepts and evaluation methods, not the empirical conclusions.

### 6. The bridge back to MAPF

- [ ] **Alsu Sagirova, Yuri Kuratov & Mikhail Burtsev — SRMT: Shared Memory for Multi-agent Lifelong Pathfinding (2025 preprint).**
  [Paper](https://arxiv.org/abs/2501.13200).

Agents exchange working-memory representations through a shared workspace. Experiments include bottleneck negotiation and POGEMA maps.

Read for the operational definition of shared memory, information access and communication scope, coordination evidence, and whether controls separate memory from communication capacity.

Boundary: this differs from our current agents having separate recurrent states and observing one another's positions. Do not equate the two architectures.

## Supporting readings

- [ ] **Iain D. Couzin — Collective Cognition in Animal Groups (Trends in Cognitive Sciences, 2009).**
  [Paper](https://doi.org/10.1016/j.tics.2008.10.002).
  Biological perspective on group decisions, local interaction, and information flow. A counterweight to jumping directly from coordination to strong claims about collective agency.

- [ ] **Giovanni Pezzulo & Michael Levin — Re-membering the Body: Applications of Computational Neuroscience to the Top-Down Control of Regeneration of Limbs and Other Complex Organs (Integrative Biology, 2015).**
  [Open-access paper](https://pmc.ncbi.nlm.nih.gov/articles/PMC4667987/).
  Deeper treatment of target states, distributed memory, and regeneration as error correction. Read after TAME and the experimental paper; this is a perspective, not a new regeneration experiment.

## Notes to take for each reading

1. **Claim:** what collective ability is being asserted?
2. **Substrate:** what can components observe, remember, and communicate?
3. **Evidence:** what is measured beyond an interesting visual pattern?
4. **Intervention:** what distinguishes competing explanations?
5. **Limit:** what does the experiment not establish?

Start with Growing NCA, then TAME. Use the readings to choose among self-organization, distributed memory, learned conventions, and maintenance/repair of collective function; do not assume these are the same phenomenon.

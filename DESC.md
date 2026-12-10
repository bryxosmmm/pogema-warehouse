# Warehouse routing: objective and evaluation

## Objective

Complete as many assigned jobs on time as possible without collisions or a growing backlog.

A job is one assigned trip to a destination. It is not a customer order, a pickup-and-drop-off cycle, or a workstation operation.

Good movement helps the fleet finish work. Taking a detour, waiting, or backing out of an aisle can be better than taking the shortest route if it keeps traffic moving. Do not reward those actions just for looking good.

## Metrics we use now

- **Offline benchmark:** mean deliveries per tick on the official lifelong scenarios.
- **Live:** deliveries per tick over the last 32 ticks.
- **Stalls:** `throughput_p10_32` summarizes slow stretches after warm-up. Report it when tick traces are available.

## Future metric: sustainable on-time throughput

Measure the highest incoming job rate the fleet can handle without a growing backlog while meeting a fixed on-time target. Pogema currently gives robots a new goal on arrival, so we cannot measure this yet.

Use the same timed jobs and deadlines for every policy. Allow longer routes more time. Count unfinished jobs as late once their deadline passes.

## Comparison protocol

- **Test routing, not dispatch.** Keep job assignment outside the policy. Do not let a policy improve its score by choosing easy jobs or skipping hard ones.
- **Match test conditions.** Use the same maps, fleet sizes, starts, and job streams across policies. Keep development cases separate from the official benchmark.
- **Enforce safety in the simulator.** Legal moves and collision-free execution are requirements, not rewards to trade for speed. The grid does not model human safety or physical clearance.
- **Separate information settings.** Compare local-only policies with each other. Report map-assisted policies separately and disclose planner compute.
- **Use controls.** Compare with the current arrival-only policy and a planner baseline. Report stalls and robots that never deliver so averages do not hide them.

## Engineering order

1. Question each requirement: what decision or behavior is it meant to measure?
2. Remove what the experiment does not need: inventory, pod handling, and workstation service stay out for now.
3. Simplify: start with fixed assignment, a shared workload, and a clear pass criterion.
4. Verify the simulator and measurements against the baselines. Then optimize and automate tuning.

## References

- [Zhang et al., *Multi-Robot Coordination and Layout Design for Automated Warehousing* (IJCAI 2023)](https://arxiv.org/abs/2305.06436) uses completed tasks per timestep to evaluate warehouse layouts.
- [Merschformann et al., *Decision Rules for Robotic Mobile Fulfillment Systems*](https://arxiv.org/abs/1801.06703) evaluates throughput capacity and order due time as separate outcomes.

Sustainable on-time throughput is our proposed combination of these ideas, not a metric copied verbatim from either paper.

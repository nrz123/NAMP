# Reusing a neural multiscale Markov planner across simulation tasks

## Research question and design

We evaluated whether a single NAMP implementation and a fixed set of planning hyperparameters could support both constraint maintenance and goal reaching. The planner estimates local transition probabilities from model queries. A learned prior and PUCT guide resolution changes. Each task supplies an action interface, dynamics, a state representation, terminal events and a score. The navigation tasks also provide geometric guidance. The flight task uses a nominal model for planning and applies disturbances at execution.

We used four existing environments and one historical checkpoint per task. The source checkpoints had different training histories. We continued each stream for three episodes, then evaluated the original and updated checkpoints on the same twelve previously unused starts per task. Both evaluations were frozen. All starts were retained. This exploratory design tests implementation and configuration reuse. It does not evaluate zero-shot weight transfer.

## Results

| Task | Success before | Success after | Cases with a changed action sequence | Informative direction comparisons |
|---|---:|---:|---:|---:|
| Periodic single tank | 9/12 | 9/12 | 7/12 | 4/12 |
| Coupled tanks | 10/12 | 9/12 | 9/12 | 4/9 |
| Local inertial docking | 8/12 | 8/12 | 0/12 | 1/4 |
| Four-gate disturbed flight | 9/12 | 9/12 | 0/12 | 0/14 |

The updated planner maintained safety for all nine feasible single-tank starts and nine of eleven feasible coupled-tank starts. Interval propagation and an independent linear program agreed on all 24 feasibility labels. Ten docking starts admitted a successful six-step sequence over nine representative actions. Eight were solved by NAMP. We did not independently classify flight feasibility.

The shared configuration produced successful trajectories in each environment. Only nine of 39 paired direction evaluations yielded unequal scores. One coupled-tank case changed from success to failure. Additional training yielded no net gain in any task. One stream per task and the limited number of starts constrain inference. The two storage tasks share a family of dynamics, and the navigation rewards encode domain knowledge. Generalization to previously unseen task families and the cost of constructing task interfaces remain open questions.

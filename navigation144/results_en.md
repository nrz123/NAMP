# Flight through narrow gates under delayed actuation

## Study question

We evaluated whether neural guidance of multiscale Markov chain search improves course completion relative to sparse single-resolution planning. We also examined whether completion and model use compare favorably with sampling-based control. This pilot evaluates the complete planning system. It cannot isolate the contribution of the learned prior from the effects of resolution changes, additional exploration and value transfer.

## Evaluation design

We generated 24 previously unused courses, eight each with six, eight and ten gates. Controllers shared initial conditions, gate locations, mass and actuator perturbations, and a time-indexed wind sequence on each course. A simplified MuJoCo vehicle advanced at 2 m/s. Control decisions occurred every 250 ms with a 50 ms command delay. The simulator checked the sweep of a 10 cm spherical body against square gates with a half-width of 46 cm, using linear interpolation within each 50 ms physics step. A separate offline solver used the realized disturbances and found a feasible input sequence for every course. Replaying all sequences in the original simulator confirmed completion. No online method received future disturbances or these sequences.

Full NAMP restored the same learned prior and PUCT statistics before each trial. The checkpoint contained 3,003 prior updates and 2,430 cumulative tree visits. Training was disabled during evaluation. During the first iteration of each decision, the planner chose three successive coarsening directions, using the newly constructed chain at each scale. Subsequent iterations preserved the selected grid spacings and rebuilt the chains using updated values. The single-resolution comparison changed only the scale limit to one. It retained sparse expansion, root-action refinement and execution checks.

CEM and an MPPI-style controller each optimized eight-step action sequences over four rounds, using either 96 or 960 candidates per round. Each controller applied the first action and shifted the sequence for the next decision. They shared the nominal delayed dynamics, waypoint rewards, discount factor and terminal conditions used by NAMP. We counted individual predicted state transitions, including initialization and excluding executed actions. Candidate rollouts stopped at termination. Actual budgets differed across methods. These counts do not measure latency.

## Results

| Method | Courses completed | Wilson 95% interval | Gates passed out of 192 | Completed with ≥8 cm gate clearance | Model calls per control step |
|---|---:|---:|---:|---:|---:|
| Full NAMP | 7/24 (29.2%) | 14.9–49.2% | 105 | 2 | 31,341 |
| Single resolution | 4/24 (16.7%) | 6.7–35.9% | 75 | 2 | 24,673 |
| CEM, 96 | 10/24 (41.7%) | 24.5–61.2% | 115 | 4 | 2,311 |
| CEM, 960 | 12/24 (50.0%) | 31.4–68.6% | 136 | 6 | 22,694 |
| MPPI-style, 96 | 11/24 (45.8%) | 27.9–64.9% | 122 | 4 | 1,931 |
| MPPI-style, 960 | 15/24 (62.5%) | 42.7–78.8% | 139 | 6 | 19,897 |

The independent unit was a course. We applied two-sided exact McNemar tests to full NAMP versus the single-resolution planner and the two higher-budget sampling controllers, with Holm correction across the three tests. Lower-budget runs were descriptive. Wilson intervals summarize marginal completion rates for this course mixture.

Full NAMP passed more gates than the single-resolution planner on 15 courses, the same number on three and fewer on six. The mean per-course fraction of gates passed increased from 40.3% to 56.8%. Six courses were completed exclusively by full NAMP and three exclusively by the single-resolution planner. The difference in completion was inconclusive (adjusted p = 0.5078). Full NAMP used 27.0% more predicted transitions per control step.

Both higher-budget sampling controllers completed every course completed by full NAMP. CEM completed five additional courses (adjusted p = 0.1250), and the MPPI-style controller completed eight additional courses (adjusted p = 0.0234). Full NAMP used 1.58 times as many predicted transitions per control step as the latter controller. On those eight discordant courses, five NAMP failures involved vehicle centers outside the opening, two involved inadequate clearance for the body at the gate plane, and one involved contact during oblique passage.

## Interpretation

The results suggest a possible improvement in intermediate progress over sparse single-resolution planning. They provide no evidence of a reduction in model calls on this task. The planner exceeded its three regular iterations in 497 of 517 decisions and reached its thirteen-iteration limit in 161. Separating the cost of root-action refinement from the cost of scale selection requires additional instrumentation. The results are conditional on one checkpoint, one vehicle model, fixed controller settings and a small set of courses. They do not establish non-inferiority, real-time feasibility or physical flight safety.

[Evaluation protocol](protocol.md) · [Paired counts](paired.csv) · [Episode records](episodes.csv) · [Feasibility replay](feasibility.csv)

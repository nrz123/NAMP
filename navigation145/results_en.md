# A finite-horizon audit of value estimates and model use

## Design

We evaluated the complete NAMP planner on 48 local initial states drawn from three regions of a planar inertial navigation task. Sixteen states approached the second circular obstacle, sixteen started alongside it, and sixteen required braking near the goal. The simulator used a 0.35 s control interval, swept segment collision checks, and a terminal speed limit of 0.85 m/s within a 0.6 m goal radius. We restored the prior network and PUCT statistics from the last planar checkpoint, continued training on six separate cases, and froze the resulting checkpoint for evaluation. Each trial independently restored the same training state.

For each initial state we computed the six-step optimal return for each of nine representative first actions. The terminal payoff was +1 for parking and −1 for collision or boundary exit, discounted by 0.97 per elapsed step. A trajectory surviving without parking at the deadline received zero. We evaluated fitted continuous first actions without rounding them to representative actions. All subsequent controls in the reference calculation were restricted to the nine representative actions. This benchmark measures agreement with an external finite-horizon control objective. The planner uses cell sampling, internal action costs and iterative value reuse, so its score has a different interpretation.

## Reference validation

A recursive Bellman enumeration in MuJoCo and an independent vectorized enumeration both evaluated 8,563,437 transitions and agreed on all 432 representative action values. A second exact solver intersected forward velocity envelopes with backward braking limits and eliminated states whose outer position bounds could not intersect the goal at any remaining arrival time. When parking was impossible, the solver separately searched for safe survival or the latest unavoidable failure. It reproduced every reference value using 258,759 transitions. This pruning rule exploits the specific dynamics of the task.

We compared full NAMP with a single-resolution version retaining the same fine-scale mechanisms, a larger-budget version and a beam search using the scenario score. The beam search received a per-state transition ceiling equal to the observed cost of the standard NAMP decision. It split the allowance equally across first actions and stopped branches upon termination. The two NAMP budgets allowed 14–18 and 28–36 fine-grid points, respectively.

## Results

| Method | Mean absolute action-value error | Mean first-action regret | Optimal first actions | Transitions per initial decision |
|---|---:|---:|---:|---:|
| Full NAMP | 0.6006 | 0.1320 | 29/48 | 12,543 |
| Larger-budget NAMP | 0.5052 | 0.1292 | 33/48 | 21,567 |
| Single resolution | 0.6016 | 0.0765 | 31/48 | 9,764 |
| Beam search | 0.0019 | 0 | 48/48 | 6,696 |
| Exhaustive enumeration | 0 | 0 | 48/48 | 178,405 |
| Exact kinematic pruning | 0 | 0 | 48/48 | 5,391 |

Regret denotes the positive part of the gap between the best representative first-action return and the return of the executed first action, each followed by an optimal representative continuation. Ties counted as optimal. Only nine initial states had a unique optimal representative action. On these states the standard, larger-budget, single-resolution and beam planners selected an optimal action in two, four, three and nine cases, respectively.

Full NAMP reduced model calls by 93.0% relative to exhaustive enumeration. It required 2.33 times the calls of exact kinematic pruning and 28.5% more calls than the single-resolution planner. The mean paired difference in absolute error between full and single-resolution planning was −0.0010, with a descriptive 95% stratified bootstrap interval of [−0.0116, 0.0094]. We resampled initial states within the three regions 10,000 times. Increasing the grid budget reduced mean absolute error by 0.0954 [0.0628, 0.1305]. The corresponding reduction in mean regret was 0.0028 [−0.0011, 0.0067].

## Closed-loop analysis

Forty-three initial states admitted a successful representative continuation. Standard NAMP preserved such a continuation after the first action in 37 cases and actually parked in 26. The single-resolution planner parked in 30 cases. An exploratory extension reran all 48 larger-budget decisions through the entire episode, reproducing the original first decisions and parking in 30 cases. No planner in these three groups parked from an approach state, although 11 of the 16 approach states were feasible. For standard NAMP, all 11 lost their last feasible representative continuation within the first three decisions.

These results identify a discrepancy between action coverage and task value. None of the standard planner's nine representative actions had outstanding unassigned successor mass at the end of the first decision on any case. Nevertheless, 156 of the 267 actions with positive reference returns received nonpositive scores. The findings motivate further study of early maneuver valuation and deadline representation. The experiment covers one map and one continuing training stream. It provides no evidence of a computational advantage over structure-aware exact planning in this setting.

[Protocol](protocol.md) · [Action-level data](actions.csv) · [Paired uncertainty estimates](paired.csv) · [Closed-loop records](closed.csv)

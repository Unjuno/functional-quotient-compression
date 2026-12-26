# MA-1081 · Readout decomposition and sensitivity

Supplement registered during the pre-audit fitting stage. The primary [protocol](PROTOCOL.json) was already fixed in commit `078aa244`. This supplement uses no outcomes to choose settings. It is descriptive. It never changes eligibility, points, intervals, speed, deployment sizes or verdict.

## Motivation

For scalar strength λ and gain vector a, the preactivation of the shared classifier is

```
b + W (x + λ a ⊙ Lx) = b + W x + λ (W diag(a)) Lx
```

in exact arithmetic. The right-hand side is an ordinary constrained local linear filter. Each contrast column has the direction of a classifier column. A free contrast map can depart from all those constraints and use a bias. The ordinary fixed spatial control also has the factorization but always takes λ = 1. For this reason a win against the native pointwise probe alone cannot establish unique expressive power. The reduced encoder and the **whole** paid head stay resident for each intervention.

## Registered comparisons

1. Use the same three paid `view` and three `spatial` models without refits. Split the 1536 dense channels at 768 per `Any_multi.py::forward_release`. The first half repeats the 40 m patch token. The second half stores the sixteen spatial tokens at the delivered 10 m output. Set the gains for the other half to zero to keep only one source of local contrast. Also evaluate both halves and neither. The original pointwise input always retains both halves.
2. Check the equivalence of the two affine forms on each cell. Record maximum absolute logit difference, relative RMS and disagreement counts from FP32 arithmetic. Verify each full-correction prediction digest against RESULTS_CORE.csv, and the view with both gains zero against the zero intervention. Keep errors visible, with no requirement for bitwise equality across algebraic reorderings.
3. Compare the true labels to the predictions for each variant over the same sites and report mIoU, class IoU, changed predictions and net corrections among valid pixels relative to neither active. Report the mIoU interaction `both − patch − subpatch + neither`. This statistic is nonlinear even when the logits are exactly additive. It is not evidence of emergent capacity.
4. Partition pixels by whether their 3 × 3 footprint crosses a boundary of a 4 × 4 patch, treating the outer edge by replication. There are 380 such pixels and 196 interiors before masking on each 24 × 24 label grid. A repeated global token has zero local contrast on interiors in exact arithmetic. Check repetition, measure any numerical residual, and report flips by region. This tests the role of the sensor, the scale multiplier and the available spatial information separately from the choice of target.
5. Compute panel means by averaging the same cells and seeds as in the primary evaluation. Report the change for every ratio and sensor. Include sign by region and loss of sensitivity under the primary zero, swapped and fixed interventions. These use the same observations. They supply no additional independent audit.

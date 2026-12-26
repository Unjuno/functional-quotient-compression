# Supplementary diagnostics

The following post-freeze summaries were specified while evaluation was in progress. They are descriptive only. They neither change the decision nor select any model.

1. For fixed pairs of methods, calculate paired AUC differences, averaged over the same three initializations. For each event compute its positive or negative placement against the opposite class, with half credit for ties. Subtract AUC and divide by the event's own class count, then sum contributions by user. Difference the resulting vectors for each comparison and average over initializations before computing the user-cluster sandwich standard error with the G/(G-1) correction. Report normal 95% intervals. These intervals condition on trained weights and on the sampled period. They omit item and calendar dependence across users and uncertainty from retraining. No multiple-comparison adjustment or population inference.
2. Report descriptive Pareto dominance for the mean over the three fixed initializations, at the complete inference payload, measured CPU QPS and both AUCs. Require weak improvement on all axes and at least one strict improvement. Also report each seed separately and a version without QPS. Wall time may move this frontier.
3. Report the same comparisons on task-level cold and repeated user-video pairs already recorded by the frozen runner. A new pair may still contain two known IDs. It is distinct from an unseen video or user.

## Latency decomposition

The first fresh seed had low eager Mirror throughput. This motivated a post hoc mechanism check, excluded from all primary gates. For each already fitted Mirror, form both rotated affine maps once. Each pairwise Givens transform operates before ReLU, so it can act on the corresponding pair of expert rows and biases in advance. Repeating the computation at serving time and materializing both maps incur different deployment costs.

Measure the canonical eager implementation, a single expanded affine map computing two task banks in one call, and native MMoE in interleaved CPU blocks. Report both the serialized standalone folded model (original shared expert rows and angles removed) and the additional resident FP32 data for a cache if the canonical payload is retained. Compare logits on the entire same evaluation set. A change above 0.0001 in any logit invalidates functional equivalence for this diagnostic. Retain the original eager decision regardless of the timing result. No retraining or new selection. This is an engineering decomposition only.

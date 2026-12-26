# Post hoc diagnostic · new users in the chronological split

The first A audit seed showed higher overall loss for DHE than full tables. Only 8,100 of 66,699 panel A and 10,961 of 72,601 panel B audit interactions have a user seen in training. Table controls map a new user to a stored average vector, whereas DHE hashes that ID without asking whether it was seen. This difference could contribute to the overall quality gap.

This exploratory intervention is proposed **after** the freeze, both panels' aggregate user counts and the first A seed scores. No frozen setting, allocation, or decision will be changed. Do not use the result for any selection, including feature choice within this experiment.

- Compare the three fixed fitted models DHE, selected rotate.tail5.2048, and bias.tail5.2048. Keep item encoding and final head unchanged. For a previously unseen user only, replace its DHE embedding with the unweighted mean over embeddings of distinct training users. Compute at export in eval mode from the frozen decoder. No optimization.
- Serialize the original complete payload plus the sorted int32 user keys, mean FP32 vector and a new decoder header. Reconstruct byte-for-byte and verify known-user predictions are unchanged. No free membership table or external statistics at serving.
- Score overall, seen user, unseen user, head and tail AUC and loss by panel and seed. Recompute both baseline and changed logits. Report differences and the mean unresolved loss relative to full tables. Keep the original fully trained comparator in view. Also compare with the fixed smoothed prior. A large hash penalty on unknown users can explain part of a failure without resolving the question about item-specific angles.
- Report CPU queries per second and p95 for the same deterministic batch in interleaved blocks (8 warmups, 32 timed). Both wrappers still execute both hashes. Charge all original MACs and one more membership lookup per event. Calculating the user mean requires one DHE vector per unique training user plus the reduction and is a one-time export cost.

This is a hypothesis about covariate support under time separation. It is not a new fresh result. A new split would be required to confirm the intervention.

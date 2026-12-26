# MA-1070 · FAIL

**H · Hypothesis.** Task-specific rotations just before the expert nonlinearities improve click and like AUC by at least .002 over the best shared control, at near-native storage and throughput.

**T · Facts.** KuaiRand-1K, six experts, two tasks, three epochs selected with two development seeds. All seven methods evaluated on 831,718 later displays with seeds 107010–107012. The 21 paid payloads reproduce both logits exactly. See the [frozen protocol](PROTOCOL.json) and [verification](VERIFICATION.json).

**D · Interpretation.** FAIL. Mean click/like AUC is .759297/.866662 vs .759355/.867641 for paired gain and .759535/.869450 for rank one. The eager Mirror costs 190,104 B and delivers 27.8–36.3% of native throughput. Precomputing rotations helps speed at a memory cost and leaves the quality issue unresolved.

**C · Alternative.** The native router and simpler gains may supply sufficient expert specialization. Separating embeddings adds more like AUC in a post hoc development comparison than separating expert weights.

**U · Open.** Other time periods, feature-specific private state, target imbalance, high-throughput kernels and capacity remain untested. See the [full results](RESULTS.md) and [post hoc checks](SUPPLEMENT_VERIFICATION.json).

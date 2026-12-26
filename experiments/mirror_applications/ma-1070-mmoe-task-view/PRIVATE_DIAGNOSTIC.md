# AM-02 · Where does separation help?

**Question.** The private control in AM-01 duplicates two components at once. Which duplication accounts for its higher like AUC on early development data?

**Scope.** This post hoc experiment was proposed after seeing AM-01 results. It runs only on the original training and development dates, never on the late sample. Its settings cannot affect the primary run, gate or decision. No new model selection.

**Design.** Use both original development seeds (107000, 107001), the same loader, initialization, shuffling and three Adam epochs. Cross sharing of categorical embeddings with sharing of the affine expert bank. Keep both native softmax gates and heads task-specific in all four cells. Compare both-private and both-shared end cells against the already recorded development logits' metrics and payload hashes. Measure deltas against the shared cell by target and the interaction `both - encoder_only - expert_only + shared` on AUC. With higher AUC better, a positive difference indicates that the first named model was more accurate at this budget. Include actual FP32 payloads with a reconstruction schema, 1024-event CPU batch timing and MAC counts. This is a finite-budget development localization of the observed gap, and cannot establish a minimum number of private parameters or generalize to another recommendation environment.

**Counter-hypothesis.** An optimization effect caused by shared gradients or by unbalanced targets can explain this fixed-update difference. Neither natural independence of tasks nor a capacity limit follows from the decomposition.

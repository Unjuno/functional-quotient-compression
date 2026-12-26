# Post hoc folding study for MA-1071

This question follows inspection of all fresh results. It cannot change the decision, model choice, training budget or protocol. No new training. The original verifier already replayed every model and score.

## Hypothesis

Let P subtract the mean of a six-dimensional vector. The trained Mirror gate applies

`softmax(B_r A_t P (W_t x + b_t))`.

Here A_t is the task rotation and B_r is the subsequent regional rotation. A task already has a native private affine map W_t, b_t. The exact matrix identity

`W'_t = A_t P W_t, b'_t = A_t P b_t`

gives an implementation using only the second rotation after the affine map. Do not center again. This absorbs a transformation that is constant within each task. Regional transformations could instead be folded into nine matrices, at a cost in duplicated weights.

## Checks

Transform the five frozen Mirror binaries and serialize a separate canonical payload with a new method tag and clear decoder semantics. Include all keys and metadata. Do not retain the original task angles or the unfused gate matrices. Compare full-panel logits and gate weights to the original. Require absolute discrepancies below 1e−5. Record the extra tensor bytes and total payload bytes separately. Compare timing in interleaved CPU batches with 20 warmups and 100 measurements per method for each seed. Also evaluate a nine-gate expansion with **three** shared task towers and compare its storage and speed. Measure the cost of the implemented dense execution, including any scores that are discarded. No fresh gate or timing changes.

This identity is a serving reparameterization. It does not prove that all regional effects can be implemented by a native model with three affine gates. It does not imply that deleting the task angles without transforming the gate weights preserves predictions.

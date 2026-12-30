# MA-543

Use CPU PyTorch and NumPy. Run PYTHONPATH=source python -m unittest discover -s tests then python source/bench.py development and fresh in a scratch copy.

Train on 128 task/state prompts for 500 steps. Freeze all nanoGPT weights. Each turn reveals a noisy task cue and input state before prediction. Oracle receives the true task. Last ignores history. Context sums all cue embeddings weighted as an EMA initialized by the first cue. Mirror computes this same sum recursively. Votes applies EMA to one-hot cues then chooses the most likely task. Fast updates a state-indexed 16 by 24 memory by delta rule from zero. No label feedback.

Serialize a single stream at turn 256 with the model. Context history is byte packed for storage; working indices are long. At 96 turns context and mirror have equal state size. Times cover 32 streams together, excluding serialization. MACs count dense LM products; update multiplies count vector scaling only, excluding context weight construction. Early accuracy uses three turns following a switch, late uses final three per segment. Stress reuses the same trained model seed.

# MA-548

Use CPU PyTorch and NumPy. Run PYTHONPATH=source python -m unittest discover -s tests then python source/bench.py development and fresh in a scratch copy.

Train all 128 clean task and state pairs for 500 steps. Freeze. Mask the task with an unused token. Fit 32 additive residuals jointly for 150 steps at all four sites (before block 0 or 1 on cue or state). Use disjoint state ranges for fitting, selection and test. The task address is supplied externally. Global shares placement only. Random samples sites and uses their fitted vectors. Full selects by validation NLL per task. Rank-three SVD and row-scaled int8 encode those same selected vectors. Stress replaces the mask by a conflicting task.

Two bits per task even for repeated placements, including global (one byte could be saved there). Header specifies architecture and mode. Model is stored once in raw parameter order. SVD expansion at load costs 576 MACs and creates an FP32 bank in memory. Timing covers the 32 loaded queries, including placement masks, excluding loading. Forward MACs count matrix products. Synthetic tasks only.

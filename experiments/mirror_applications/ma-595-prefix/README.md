# MA-595

Run PYTHONPATH=source python -m unittest discover -s tests then python source/bench.py development and fresh in a scratch copy with CPU PyTorch and NumPy.

Fit nanoGPT on 128 permutations transitions. Freeze. Adapt to 96 cases with masked task token. Test remaining 32 cases with masked or conflicting token. Task ID is supplied externally. All pretraining cases are known. Use 200 full-batch updates for each intervention. Shared and separate codes start with identical forward functions. Separate copies the task code and optimizes it independently. The adapter is a residual linear rank-four map on both positions after block one, modulated by the task coordinates. Shuffle reuses the shared fit with adapter IDs cyclically shifted by one.

Measure 32 loaded predictions including prompt generation. Dense MACs per example exclude eight adapter gain multiplies where applicable. All serialized parameters are FP32. Stress repeats identical training with a changed evaluation cue.

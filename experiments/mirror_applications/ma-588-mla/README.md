# MA-588

Run PYTHONPATH=source python -m unittest discover -s tests then python source/bench.py development and fresh in a scratch copy with CPU PyTorch and NumPy.

A rank-eight latent feeds a two-matrix ReLU decoder. Distill two-head teacher distributions. Fit 250 steps, select eight of 24 factors, physically slice both matrices and restart Adam for 150 more steps. Keep factors whose individual removal most increases validation NLL. Compare magnitude, random, unpruned, width eight from scratch and linear. All models restart Adam and reuse the same batch indices. The compact payload does not require original IDs. Preserved IDs in results are provenance only.

Cache is one FP16 record per 16-token history. Timing starts after loading and includes reconstruction and attention on 256 histories. Matrix MACs exclude activation and softmax. Validation NLL before and after refit uses FP32. Test excess NLL uses the reloaded cache. Stress changes the teacher to a linear decoder. This is a fixed-update comparison.

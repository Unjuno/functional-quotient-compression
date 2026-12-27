# MA-1096 | Natural adapter gauge audit

Use Python with PyTorch CPU and scikit-learn. From this folder run

```bash
export PYTHONPATH=source OPENBLAS_NUM_THREADS=1
python source/audit.py development
python source/audit.py fresh
python -m unittest discover -s tests
```

Uses the scikit-learn packaged UCI optical recognition of handwritten digits dataset (Alpaydin and Kaynak). Each seed trains one parity MLP. Ten independent one-vs-rest adapters target only the second 64 by 64 layer, vectorized with separable losses. Only digits 0 to 5 contribute adapter deltas to the basis. All tasks have labeled training examples, including digits 6 to 9. The test images are disjoint within each seed.

The principal span is an uncentered task delta SVD analogue of PA353. The mean delta supplies paired orthogonal directions for the diagonal code and dense core. This is related to PA372. No novelty claim. Source coefficients are refit too. Transformation tests follow PA358 to PA360. Projector overlap is mean trace product divided by four over all source and held pairs. The gauge trial applies one invertible matrix per task, reconstructs every basis and repeats optimization. Summarized drift covers logits, projector entries, overlaps and average relative errors. No claim for arbitrary ill-conditioned matrices or repeated singular values.

Inference includes decoding from the reloaded ten-task payload. Each input-task pair uses 8256 linear MACs. Decoding adds the listed matrix MACs per task, plus elementwise scaling and addition. Wall time covers all ten tasks, 540 images each, with the first hidden layer computed once. CPU timing excludes deserialization. Fit time includes basis construction where applicable. Add base_s once and source_bank_s once for shared methods. The latter conservatively times all ten rank-four fits together. Each training stage uses 100 updates. See FREEZE.md for details.

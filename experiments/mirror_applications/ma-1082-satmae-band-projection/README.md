# MA-1082 · SatMAE band projection sharing

[PA344](https://arxiv.org/abs/2207.08051) already assigns separate convolutions and channel encodings to multispectral groups. The additional freedom here is a four-dimensional orthogonal input transformation relating the two equal-width groups. A separate two-channel SWIR projection remains fully paid.

[Protocol](PROTOCOL.json) · [Status](STATUS.md)

[Upstream](https://github.com/sustainlab-group/SatMAE/tree/0b210aceb37a14bbbd897110db5b104b3271d818) specifies 12 attention heads in its Base factory. The [MVRL mirror](https://huggingface.co/MVRL/satmae-vitbase-multispec-pretrain/tree/0890e457fc6ed7b88671c985dcf5c2498a3d6ce2) specifies 16. The weights alone cannot determine attention partitioning. The experiment fixes 12 as primary and reports the native 16-head result separately.

## Reproduction

Use Python 3.12 with the versions in requirements.txt. Set EO to a scratch directory with space for EuroSAT, the public SatMAE weights and paid exports. The historical MA-1079 folder in this repository supplies spatial metadata functions and fixed site digests only. All model and tuner inputs are independent of the DOFA results. The legacy channel normalization uses the official Sentinel constants with ten retained bands reordered to the EuroSAT TIFF layout.

```sh
export PYTHONPATH=source OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=3 OMP_NUM_THREADS=3
python -B -m unittest discover -s tests
python -B source/rebuild82.py
python -B source/verify82.py
```

On a clean machine rebuild82 downloads the pinned inputs, reconstructs the loaded encoder and patch banks, recomputes train, validation and test features and refits all readouts. It compares hashes. No timing rows are replaced. On the original worker the retained scratch files allow running verify82 directly. The verifier re-exports every paid state, replays edge batches for both splits, checks all predictions with a separate FP64 linear calculation and checks scores against scikit-learn. Exact file hashes depend on serialization versions and exact feature digests may depend on CPU backend.

Original preparation ran develop.py, committed the development evidence, ran audit82.py freeze, committed the lock, then ran audit82.py audit. The test stage checks the hashes of source, development choices and historical selection code. The opening commit must be the immediate child of the fit commit. An interrupted audit may resume from matching test feature digests. The test image IDs exclude A–E from MA-1079, verified by individually replaying five selection digests. Locations can share geography with earlier experiments.

## Scope and operations

The inference path contains three 8×8 stride-8 convolutions over groups of four, four and two channels. Every method carries frozen patch and channel positional tensors, a class token and a 12-block encoder. The no-group intervention zeroes the channel part and retains its bytes. The official masking function permutes tokens even with masking fraction zero. The local deployment omits this permutation because self-attention is permutation equivariant after positional addition and the readout takes a token mean. A numerical comparison is made on two images at each head count. Compatibility adapters remove the obsolete null qk_scale argument and restore the NumPy float alias while building the official model. The release decoder is checked on load and excluded from inference.

The projection payload includes all three biases, SWIR weights and a method descriptor. The diagonal and wavelength controls operate by scaling input channels. The unconstrained and orthogonal transforms are applied directly before convolution. Low-rank corrections use separate convolutions. MAC estimates include the patch, linear projections, attention matrix products, feed-forward layers and readout. Sampling, normalization, nonlinearities, indexing and comparisons are excluded from MACs. The full timer includes radiometry and resizing of in-memory images. The patch timer starts with resampled images. Measured inference does not evaluate the reference path used for diagnostics. Four training subsets per method share one set of frozen features. The reverse intervention uses the original View readout without refitting. Its tag changes the length of serialized metadata slightly.

[Results](RESULTS.md) · [Verification](VERIFICATION.json)

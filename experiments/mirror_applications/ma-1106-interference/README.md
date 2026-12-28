# MA-1106 | Shared direction interference

Run in the MA-1098 CPU PyTorch and scikit-learn environment.

```bash
export PYTHONPATH=source:../ma-1098-base-spectrum/source OPENBLAS_NUM_THREADS=1
python source/mix.py development
python source/mix.py fresh
python -m unittest discover -s tests
```

UCI optical recognition of handwritten digits. Pretrain a 64-64-64-1 MLP on odd versus even. Freeze it and fit ten rank-two second-matrix adapters for one-vs-rest digit recognition. Each stage uses 100 full-batch Adam steps at .01 with balanced BCE. Per split 1257 training and 540 held images. All component tasks contribute to the dictionary, no pair fitting. Score each even and odd pairing only on images of those two digits. Average balanced NLL over pairs then seeds. Images recur across pairs.

PA357 motivates calibration by shared output directions. This is an inspired control. Estimate average column projector from rank-two update SVD, keep two leading eigenvectors and divide each projected coefficient row by one plus its eigenvalue. View discards a row if its two signed contributions have negative inner product. TIES trims in reconstructed matrix space. See FREEZE.md.

Warm CPU time covers ten calls averaged over all 540 images and all contrasts, including images later masked out. The logit comparator reconstructs its ten updates each call. Other methods preassemble 25 matrices. Cold time includes parsing, the individual-task diagnostic forward, and pair construction where needed. MACs count forward linear layers only. Do not interpret timing differences as a speed advantage.

After scoring, run `python source/orientation.py` for a separate diagnostic on the same splits. It checks all three direct payload hashes, flips the signed delta and output together, and separately subtracts the base logit. These results cannot select a new configuration.

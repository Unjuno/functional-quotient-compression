# MA-1084 • Two TerraMind sensor directions

See PROTOCOL.json and FREEZE.md for decision rules. Run inside this directory on CPU with EO pointing at an external cache. Clone IBM/terramind at 7cc21a99ab5f7a6f57e1d6a7495f8dd04256014b into $EO/terramind and torchgeo/terratorch at 1d45f7fcb3b4f70f84c918afefe96cabfad98434 into $EO/terratorch. Install packages in environment.txt. For every filename in weights.json download the corresponding Hugging Face repository at the listed revision into $EO and verify SHA256. TerraMesh validation prefixes are fetched on demand at the revision in source/sites.py. Keep the external data under their original licenses (MajorTOM / TerraMesh CC BY-SA 4.0). No model or image redistributions here.

```bash
export PYTHONPATH=source OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=3 OMP_NUM_THREADS=3
mkdir -p runs
python -B source/run.py dev
python -B source/run.py fresh
python -B source/score.py
python -B -m pytest -q tests
```

TerraTorch's registry decorators are replaced by identity functions and Hub lookups by local paths. Generation, tokenizers and diffusion use unmodified upstream code. The two directions are instantiated separately for evaluation, with one copy of identical trunk tensors in the serialized package. A single generator can be materialized at a time. The two original tokenizer releases are charged whole, including any unused encoder state. File bytes describe this deployment convention, not a minimal decoder-only export. The Tiny checkpoint is used for fitting and reference only. install reloads every generator tensor from serialized buffers on top of the tokenizer-equipped shells. The reference and replay must agree exactly on the first native batch. Reconstructed tables are dense in memory.

For each modality the factorization stores independent vocabulary rows of coefficients. The common principal subspace is fitted from summed Gram matrices. After each shared fit the second target's coordinate blocks minimize least squares under orthogonality for View, or without it for block. The diagonal and free block baselines use the same covariance update heuristic and refit coefficients by pseudoinverse. They have no guarantee of global optimality. Transpose reverses the rotation at inference only. Independent PCA gives the optimal per-table rank-constrained Frobenius error. Shared96 and shared97 bracket the View byte budget.

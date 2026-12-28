# MA-1114 | Adapter break-even by bank size

Use the MA-1098 CPU PyTorch and scikit-learn environment.

```bash
export PYTHONPATH=source:../ma-1098-base-spectrum/source OPENBLAS_NUM_THREADS=1
python source/front.py development
python source/front.py fresh
python source/report.py
python -m unittest discover -s tests
```

UCI optical recognition of handwritten digits. Pretrain parity on 1257 images and fit two banks on the same training split. Score 540 disjoint images. Ten one-vs-rest tasks and ten cyclic adjacent unions use matched order, nested prefixes. Each stage has 100 full-batch Adam steps at .01. All updates target the second 64 by 64 weight. Train all tasks independently with separable BCE. No held images enter the dictionaries. This measures storage of existing adapters.

PA351 and PA352 motivate joint left and right singular bases with dense cores. PA355 motivates task-output-input TT-SVD. PA357 motivates checking asymmetric transfer. View uses paired mean delta directions and diagonal gains, private adds an independent rank-one SVD of each residual. File sizes include frozen base and task IDs. A single role costs 8256 linear MACs. Warm time covers all requested roles and 540 images after materialization, sharing first-layer computation. Fit time is for all ten roles, build and decode are specific to each prefix. No GPU QPS.

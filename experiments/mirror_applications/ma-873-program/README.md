# MA-873 · Online recovery of unseen compositions

PA234 and PA217. Reopen the structural pause by learning eight scalar quadratic modules and four bilinear combination rules independently from noisy examples. The rules combine module output with a second input. Reserve one rule per module for adaptation, four episodes each. No held program output enters primitive fitting.

    export PYTHONPATH=source OPENBLAS_NUM_THREADS=1
    python -m unittest discover -s tests
    python source/program.py development
    python source/program.py fresh

Alternating search scores eight modules and four rules twice. Joint search builds all candidate polynomials temporarily, stores factors and a packed ID. Cartesian retains all polynomials. Seen-only lookup excludes the eight target combinations. SVD and direct fit coefficients by ridge. Sizes include 32 episode states and the two-byte schema. Primitive generation and discovery time is recorded as setup. Adaptation includes candidate construction, selection and solves. Each candidate requires six polynomial terms per support. Query timing after reload uses precomputed features for all methods. Count one address byte for joint and two for alternating, a representation choice rather than an inherent lower bound.

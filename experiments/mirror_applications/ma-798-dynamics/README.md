# MA-798 · Signed nonlinear recurrent composition

PA212 mechanism. The November task-view diagnostic paused static factorization after MA-796/797. Here each two-dimensional atom projection rotates by its first coordinate before applying its signed weight. The resulting nonlinear map is evaluated separately on current input, previous state or updated state before readout. Matched recurrent controls use linear, tanh and sigmoid-gated projections. The frozen teacher backbone is shared with students. Teacher residuals have three directions per component and students have two.

    export PYTHONPATH=source OPENBLAS_NUM_THREADS=1
    python -m unittest discover -s tests
    python source/dynamics.py development
    python source/dynamics.py fresh

The four cyclic pairs are training tasks. The two remaining pairs are held for every sign pattern. Inputs are fresh Gaussian innovations. Test lengths exceed training lengths. Evaluate global relative RMS over 64 steps, repeat after zeroing all codes and dropping the first active component. Perturb the first initial coordinate by 1e-4. Timing covers ten full batches after decoding. Matrix MACs count all four components, excluding elementwise operations and trig. Inference payload includes the transition, both factor matrices, all 24 int8 codes and a format header.

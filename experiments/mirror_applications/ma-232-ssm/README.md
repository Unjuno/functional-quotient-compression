# Expert trace execution
From this directory run PYTHONPATH=source python -m unittest discover -s tests then python source/bench.py development and python source/bench.py fresh with NumPy, GCC, OPENBLAS_NUM_THREADS=1 and OMP_NUM_THREADS=1.

MoE offloading (2312.17238) motivates locality controls and additive quantization (2401.06118) motivates compact codes. PA11 motivates addresses. No transfer benchmark. Trace starts with empty derived caches. Eager expands all, hot expands four fixed IDs, lazy memoizes every request, LRU retains four. Full holds expanded weights. Fused applies rotation and ReLU after GEMM. Int8 stores signed angles with a paid scale. Both on-demand methods compute trigonometric coefficients per request.

Output bandwidth is logical, not hardware traffic. Cache bytes count resident matrix payload plus serialized one-byte IDs. Python object overhead and temporary buffers are excluded. Times include setup and dispatch but exclude compilation and trace generation. Hit means lookup of a previously expanded derived matrix. Full and on-demand methods bypass this cache. MACs cover matrix products only.

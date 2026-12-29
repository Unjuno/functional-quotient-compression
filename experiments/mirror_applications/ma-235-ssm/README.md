# Batched view execution
From this directory run PYTHONPATH=source python -m unittest discover -s tests then python source/bench.py development and python source/bench.py fresh with NumPy, GCC, OPENBLAS_NUM_THREADS=1 and OMP_NUM_THREADS=1.

BatchEnsemble and MegaBlocks motivate comparing shared GEMM and grouped dispatch. PA11 motivates keyed output transforms. Full uses expanded roles with grouped GEMMs. Group sorts rows then scatters before the same indexed AVX2 epilogue used by SIMD. Scalar uses the same compiler settings with automatic vectorization disabled. This measures explicit SIMD vs scalar, not vs compiler auto-vectorization. GCC and AVX2 required. Native functions expect contiguous float32 inputs and contiguous uint8 IDs from 0 to 31 generated internally.

Logical bandwidth counts output bytes only, not DRAM traffic. MACs exclude pointwise work. Setup excludes compilation. Persistent derived tensor caches exclude temporary workspace. Warm timing includes call and indexing overhead. No optimizer updates.

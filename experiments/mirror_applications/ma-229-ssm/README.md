# Batched view execution
From this directory run PYTHONPATH=source python -m unittest discover -s tests then python source/bench.py development and python source/bench.py fresh with NumPy, GCC, OPENBLAS_NUM_THREADS=1 and OMP_NUM_THREADS=1.

BatchEnsemble motivates packing independent inputs. FlashAttention motivates counting memory passes, without testing attention here. PA11 motivates role keys. Each role applies the same dense weight then an output rotation and ReLU. Full stores independently expanded equivalent matrices. Fold regenerates those matrices. Loop invokes NumPy per role. Packed flattens input for a single GEMM. Fused uses a separate native C pass over the GEMM output combining rotations and ReLU. The fused comparison includes implementation language and temporary allocation effects.

Logical bandwidth counts output bytes only, not DRAM traffic. MACs exclude pointwise work. Setup excludes compilation. Persistent derived tensor caches exclude temporary workspace. Warm timing includes call and indexing overhead. No optimizer updates.

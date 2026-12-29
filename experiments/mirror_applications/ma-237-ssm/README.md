# Tensor Core layout feasibility only
Run PYTHONPATH=source python -m unittest discover -s tests then python source/tile.py development and python source/tile.py fresh with NumPy and one BLAS thread.

BatchEnsemble motivates batched weight sharing. FlashAttention motivates checking tile alignment and data movement. PA11 motivates keyed transforms. CPU einsum contracts 16-square tiles with fp16-rounded operands converted to fp32. Timing includes conversion and padding, not a GPU performance estimate. Output bandwidth counts logical fp32 result bytes. Full stores all rotated matrices in half precision. Flat and tiled use identical angle budgets. Gain stores cosine only. Tail padding increases scheduled dense MACs by 32/17. No Tensor Core kernel was executed.

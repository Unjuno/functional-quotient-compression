# MA-066 serial KV
PYTHONPATH=source python -m unittest discover -s tests
Run python source/cache.py development then fresh. NumPy and SciPy, one BLAS thread.
MA-062 labels now count distinct layer banks (MHA four, GQA2 two, MQA one). Each layer reads the same memory with its own Q/O. Hence folding holds by induction despite query changes. Negative uses unrelated teacher weights and supplied unrelated template, not a fitted approximation. Dense decode MACs exclude softmax, residuals and cache construction. Temporary expansion excluded from persistent bytes.

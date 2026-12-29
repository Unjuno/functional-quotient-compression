# MA-386 | Prompt mixing from context

PA56 and PA57 motivate a task-free router and a shared general component. Fit a single linear router on observed outputs with the full frozen bank. Use identical router weights with full, quantized and PCA representations. The mean prompt is added once. Hard projection selects one code. Oracle routing replaces the inferred distribution before any hard selection. Uniform has no router and breaks ties at index zero.

Run python source/bench.py development then fresh with single-threaded NumPy and PyTorch. Common training time repeats across routed conditions. Payloads include the header, router where used, scales and arrays. Forward timing includes dequantization and routing. Dense MACs include one-hot mixing. This tests synthetic mixtures only.

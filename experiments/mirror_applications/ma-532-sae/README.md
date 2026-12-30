# MA-532

Run PYTHONPATH=source python -m unittest discover -s tests then python source/bench.py development and fresh from here with CPU PyTorch and NumPy. Use a scratch copy to preserve timings.

200 Adam updates on 32 cyclic sequences per step. Fit SAE 250 steps on 512 prefixes. Fit all 16 intervention targets on 128 independent prefixes for 60+40 steps. Quantize once after fitting. Compare on 256 new random prefixes and 16 cyclic prefixes repeated 16 times. Accuracy measures forcing the requested next token. Full is sparse FP32. Folded controls store the resulting hidden shifts. Times include decoding, final hidden computation once per prefix and all target logits. Additional MAC counts cover dense bank reconstruction only. Single thread, native float32 on little endian CPU.

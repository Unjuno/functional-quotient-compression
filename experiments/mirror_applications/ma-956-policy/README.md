# MA-956 | Compile reflection policies

PA280 motivates learning augmentation parameters. This restricted C2 model learns an axis from score supervision using the identity/reflection average. The exact projection formula avoids materializing reflected examples. CPU PyTorch and NumPy from a scratch copy:
`PYTHONPATH=source python -m unittest discover -s tests`,
`python source/policy.py development`, then `python source/policy.py fresh`.

All evaluations decode the recorded payload. Header 32 bytes plus 8 bytes for the readout. Four float32 centroids plus 64 packed 2-bit indices cost 32 more bytes. Time includes decoding and projection over 32768 examples. Per batch form 64 unit vectors and projected readouts then two MACs per example. Compilation time includes serialization. Oracle is diagnostic.

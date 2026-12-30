# MA-579

Run PYTHONPATH=source python -m unittest discover -s tests then python source/bench.py development and fresh from a scratch copy with CPU PyTorch and NumPy.

Train and freeze the MA-577 synthetic 16-32-16 ReLU network. No gradient updates during search. Minimize output MSE on 16 examples with either 17 sign masks or 17 tied angles at fixed signs. Zero uses only quantized second-layer weight error. Learned fits sixteen angles by 96 evaluations. Search time includes candidate scoring, excludes common sign pool generation and serialization. Only the winning signs and parameters are stored.

Use symmetric signed 4-bit projection weights and hidden activations with per-column and per-example scales respectively. Dequantize weights at load. MACs count dense products per example. Timing includes runtime activation quantization and dense rotation over 1024 examples. Stress uses shifted queries with the same fitted model.

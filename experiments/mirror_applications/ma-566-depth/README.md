# MA-566

Run PYTHONPATH=source python -m unittest discover -s tests then python source/bench.py development and fresh in a scratch copy with CPU PyTorch and NumPy.

Train the same 128 primitive transitions with deterministic LayerDrop cycling through four single omissions and full depth. Freeze the model. Cache four single-omission outputs. Fit corrections before the final norm using all states. Global fits one shared affine, bias learns per-layer offsets, mirror learns per-layer affine deviations summed across omitted layers and mean averages them. Test all double and triple omissions in lexicographic order. Full is evaluated once per condition. Stress repeats training from the same seed.

Model bytes cover the whole switchable executor. Fixed bytes cover one physically sliced executor including its header and merged correction. Every sliced replay is checked against dynamic skipping. Timing covers dynamic routing, correction and loaded inference on 128 inputs. Dense MACs exclude normalization, code summation and the common 16 affine multiplications (identity on uncorrected paths). No claim of state or task generalization.

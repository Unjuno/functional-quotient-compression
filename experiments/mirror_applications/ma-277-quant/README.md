# INT8 input views
PA22 motivates transforming activations before a frozen quantized weight. Compare a single exact pair Cayley stage to two angle stages with strides one and two. Rank one LoRA is an int8-base analogue of QLoRA (2305.14314). Fit all codes using the same frozen float proxy. Only inference is quantized. Row scales come from each transformed input. The replay path reads int8 weights directly and rescales int32 outputs. No dense float weight is reconstructed. The LoRA residual uses original float inputs. MAC proxy excludes quantization and trig, included in timed forwards.

Run PYTHONPATH=source python source/bench.py development then fresh using PyTorch 2.6 CPU. No GPU available.

## Post-hoc diagnostic
Run PYTHONPATH=source python source/equivalence.py. Two exact Cayley stages with matching pairings and parameters tan(angle/2) reproduce the Mirror transform away from half-turn singularities. This separate random-input check concerns the prequantization function only. It leaves the protocol and primary decision unchanged. The one-stage comparator cannot support a Mirror-specific advantage.

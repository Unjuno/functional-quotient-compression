# MA-536

Run PYTHONPATH=source python -m unittest discover -s tests then python source/bench.py development and fresh in a scratch copy with NumPy and CPU PyTorch.

Predict synthetic residual interventions on eight tasks. Each task scales shared ReLU activations before decoding and optionally adds local ReLU outputs. Only decoded changes supervise training. The rare subset activates at least one thresholded teacher feature. Stress shares both rare features across tasks. Teacher weights are discarded. All students see 192 inputs per task for 400 steps and 512 independent queries per task. Initialization resets per model. No tuning.

Wide and mirror have 24 physical features. Matched has 20 shared features (16 bytes below mirror). Header includes task count, dimensions and split. MAC per query excludes biases, ReLU and separately counted gain multiplies. Timing uses all 4096 queries after reload, including empty tensor operations. No sparse kernel speed claim.

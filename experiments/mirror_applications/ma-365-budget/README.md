# MA-365 | Depth confidence calibration

PA50 motivates input-dependent exit depth. The classifier accumulates scalar evidence and predicts its sign. The raw margin sigmoid and shared learned logistic head ignore depth. Bias adds three offsets. Mirror scales shared logits by three positive temperatures expressed as exponentiated parameters. Independent heads use separate slopes and intercepts.

Run python source/bench.py development then fresh with CPU PyTorch. BCE trains on all available depths. The audit evaluates calibration over decisions actually reached and separately over accepted exits. Forced final predictions have no exit confidence. Timing includes shrinking the active batch. The full baseline sums all increments directly. Counts and average depth measure active work. The 128-byte header specifies the fixed rule, threshold and horizon.

# MA-580

Use CPU PyTorch and NumPy. Run PYTHONPATH=source python -m unittest discover -s tests then python source/bench.py development and fresh in a scratch copy.

Train two MLPs with a fixed paid top-one router for 350 full updates each. The teacher is a shared ReLU FFN with expert gains. Tied ignores routing but computes scores. Gain adds channel scaling. Rotation and mirror calibrate the respective trained models without changing specialization. Folded absorbs the same gains into four separate output matrices before independent calibration. FP is the unquantized gain model. No joint gradient training of angles.

Calibrate post-ReLU signed Hadamard and independent pair angles by greedy descent against teacher outputs. Retain identity if no improvement. Use symmetric 4-bit weights on the second projection and per-token hidden quantization. Store two codes per byte with FP32 output scales. Decode once to FP32. Loaded timings include routing, activation quantization, rotations and dispatch where applicable. MAC per example includes router and dense rotations. No kernel speed claim.

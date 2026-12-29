# MA-277
H Two-stage input rotation reduces aligned NMSE 10% vs single stage OFT and rank one QLoRA-style at no more than QLoRA bytes without dense transformed weight in inference.
T [277011, 277012, 277013]. NMSE Mirror 0.04570, gain 0.12832, OFT 0.09718, int8 LoRA 0.12408. 3/3 wins vs all. 5252 vs 6276 B. Means (aligned NMSE, stress NMSE, aligned ms per 2048 inputs, bytes) {'base': (0.1385, 0.06085, 0.91175, 4228), 'gain': (0.12832, 0.06016, 0.84838, 5252), 'lora': (0.12408, 0.0001, 0.72001, 6276), 'mirror': (0.0457, 0.06005, 4.58482, 5252), 'oft': (0.09718, 0.06043, 1.93423, 4740)}.
D PROMISING on CPU.
C Block teacher favors local rotations. Two stages have twice the angles of single-stage OFT and match two Cayley stages (post-hoc EQUIVALENCE.json). Dynamic activation quantization changes errors.
U GPU VRAM and speed, NF4 QLoRA, quantization-aware training and language models.

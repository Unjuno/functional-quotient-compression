# MA-306
H One-bit signed superposition retains >=95% old decisions at eight masks with <=25% packed mask bits and lower bit error than majority and cyclic shift binding.
T [306011, 306012, 306013]. Eight masks top1 0.2866, bit error 0.3634, majority agreement 0.5913. 1024 vs packed 8192 bits. Means (agreement 2/4/8/16, stress bit error at 8, aligned ms at 8) {'int8': ([0.33073, 0.3303, 0.28664, 0.25964], 0.3611, 0.18277), 'majority': ([0.58724, 0.61502, 0.59133, 0.59748], 0.36282, 0.04228), 'mirror': ([0.33073, 0.3303, 0.28664, 0.25964], 0.3611, 0.12718), 'packed': ([1.0, 1.0, 1.0, 1.0], 0.0, 0.03309), 'shift': ([0.39583, 0.30859, 0.28162, 0.26684], 0.36323, 0.10184)}.
D FAIL on CPU.
C Sign unbinding commutes with thresholding. More accumulator precision cannot repair interference under this decoder.
U Learned keys and sparse private exceptions.

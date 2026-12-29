# MA-051
H Shared QKV rotations with soft routing recover routed attention at lower storage than equally routed MHA.
T Seeds [51011, 51012, 51013]. soft excess NLL 0.000725589 at 2304 B vs bank 0.0028842 at 4480 B. Private 0.0657632. Hyper 0.00567544, tie 0.0281658, alternate 0.0237192, mean removal cost 0.01881. Mean eval 3.951 vs bank 5.073 ms. Independent teacher bank excess 0.00304039.
D PROMISING by the aligned mean gate only. Private projections lose quality when shared.
C Exact teacher structure permits denoising. The independent estimate retains all observation noise. Head removal also measures dependence on the supplied output map.
U Exact same-byte full MHA, learned readout, natural token prediction and cached serving.

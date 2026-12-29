# MA-050
H Shared QKV rotations with top routing recover routed attention at lower storage than equally routed MHA.
T Seeds [50011, 50012, 50013]. top excess NLL 0.000943392 at 2304 B vs bank 0.00351637 at 4480 B. Private 0.100675. Hyper 0.00717155, tie 0.0352239, alternate 0.0247719, mean removal cost 0.02416. Mean eval 4.607 vs bank 11.014 ms. Independent teacher bank excess 0.00400267.
D PROMISING by the aligned mean gate only. Private projections lose quality when shared.
C Exact teacher structure permits denoising. The independent estimate retains all observation noise. Head removal also measures dependence on the supplied output map.
U Exact same-byte full MHA, learned readout, natural token prediction and cached serving.

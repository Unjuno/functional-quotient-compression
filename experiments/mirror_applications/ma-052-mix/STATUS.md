# MA-052
H Shared QKV plus per-head input rotation preserves head utility and NLL against independent heads at lower bytes.
T Seeds [52011, 52012, 52013]. QKV excess NLL 0.0021171 at 2048 B vs bank 0.00796531 at 4224 B. Private 0.219878. No roles 0.149954, hyper 0.0150984, tie 0.0835034, mean removal cost 0.07696. Mean eval 5.051 vs bank 5.421 ms. Independent teacher bank excess 0.00877636.
D PROMISING by the aligned mean gate only. Private projections lose quality when shared.
C Exact teacher structure permits denoising. The independent estimate retains all observation noise. Head removal also measures dependence on the supplied output map.
U Exact same-byte full MHA, learned readout, natural token prediction and cached serving.

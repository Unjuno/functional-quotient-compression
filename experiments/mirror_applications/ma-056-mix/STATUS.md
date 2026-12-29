# MA-056
H Shared QKV plus per-head input rotation preserves head utility and NLL against independent heads at lower bytes.
T Seeds [56011, 56012, 56013]. QKV excess NLL 0.00221669 at 2048 B vs bank 0.00844935 at 4224 B. Private 0.24962. Hyper 0.0329377, tie 0.12977, mean removal cost 0.08716. Mean eval 5.352 vs bank 5.155 ms. Independent teacher bank excess 0.0091449.
D PROMISING by the aligned mean gate only. Private projections lose quality when shared.
C Exact teacher structure permits denoising. The independent estimate retains all observation noise. Head removal also measures dependence on the supplied output map.
U Exact same-byte full MHA, learned readout, natural token prediction and cached serving.

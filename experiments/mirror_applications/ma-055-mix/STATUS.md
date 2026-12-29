# MA-055
H Shared QKV plus per-head input rotation preserves head utility and NLL against independent heads at lower bytes.
T Seeds [55011, 55012, 55013]. QKV excess NLL 0.00185773 at 2048 B vs bank 0.00776043 at 4224 B. Private 0.17972. Hyper 0.0215571, tie 0.0943053, mean removal cost 0.05813. Mean eval 5.445 vs bank 5.303 ms. Independent teacher bank excess 0.00738853.
D PROMISING by the aligned mean gate only. Private projections lose quality when shared.
C Exact teacher structure permits denoising. The independent estimate retains all observation noise. Head removal also measures dependence on the supplied output map.
U Exact same-byte full MHA, learned readout, natural token prediction and cached serving.

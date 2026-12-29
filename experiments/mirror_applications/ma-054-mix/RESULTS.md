# MA-054
H Shared QKV plus per-head input rotation preserves head utility and NLL against independent heads at lower bytes.
T Seeds [54011, 54012, 54013]. QKV excess NLL 0.000176997 at 2048 B vs bank 0.000685491 at 4224 B. Private 0.0248548. Hyper 0.00168587, tie 0.00672018, mean removal cost 0.00482. Mean eval 6.045 vs bank 4.212 ms. Independent teacher bank excess 0.000960831.
D PROMISING by the aligned mean gate only. Private projections lose quality when shared.
C Exact teacher structure permits denoising. The independent estimate retains all observation noise. Layer removal also measures dependence on the supplied output map.
U Exact same-byte full MHA, learned readout, natural token prediction and cached serving.

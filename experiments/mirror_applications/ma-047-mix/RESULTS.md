# MA-047
H Shared QKV plus per-head input rotation preserves head utility and NLL against independent heads at lower bytes.
T Seeds [47011, 47012, 47013]. QKV excess NLL 0.00349425 at 2816 B vs bank 0.00625073 at 4224 B. Private 0.132566. Global 0.11069, group tie 0.0553495, hyper 0.0272821, tie 0.145282, mean removal cost 0.04830. Mean eval 6.923 vs bank 5.332 ms. Independent teacher bank excess 0.00709204.
D PROMISING by the aligned mean gate only. Private projections lose quality when shared.
C Exact teacher structure permits denoising. The independent estimate retains all observation noise. Head removal also measures dependence on the supplied output map.
U Exact same-byte full MHA, learned readout, natural token prediction and cached serving.

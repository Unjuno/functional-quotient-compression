# MA-045
H Shared QK plus per-head input rotation preserves head utility and NLL against independent heads at lower bytes.
T Seeds [45011, 45012, 45013]. QK excess NLL 0.00120106 at 2816 B vs bank 0.00420945 at 4224 B. Private 0.0946728. Hyper 0.0139963, tie 0.0547725, mean removal cost 0.05718. Mean eval 3.937 vs bank 4.818 ms. Independent teacher bank excess 0.00399977.
D PROMISING by the aligned mean gate only. Private projections lose quality when shared.
C Exact teacher structure permits denoising. The independent estimate retains all observation noise. Head removal also measures dependence on the supplied output map.
U Exact same-byte full MHA, learned readout, natural token prediction and cached serving.

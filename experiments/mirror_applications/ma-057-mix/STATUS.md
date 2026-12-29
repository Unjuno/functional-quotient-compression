# MA-057
H Shared O plus per-head input rotation preserves head utility and NLL against independent heads at lower bytes.
T Seeds [57011, 57012, 57013]. O excess NLL 0.000656848 at 3584 B vs bank 0.00174264 at 4224 B. Private 0.109961. Hyper 0.00761778, tie 0.0458354, mean removal cost 0.04818. Mean eval 6.934 vs bank 5.873 ms. Independent teacher bank excess 0.00154504.
D PROMISING by the aligned mean gate only. Private projections lose quality when shared.
C Exact teacher structure permits denoising. The independent estimate retains all observation noise. Head removal also measures dependence on the output map.
U Exact same-byte full MHA, unknown QKV, natural token prediction and cached serving.

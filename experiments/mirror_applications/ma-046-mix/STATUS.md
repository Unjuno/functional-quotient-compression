# MA-046
H Shared VO plus per-head input rotation preserves head utility and NLL against independent heads at lower bytes.
T Seeds [46011, 46012, 46013]. VO excess NLL 0.00224739 at 2816 B vs bank 0.00468698 at 4224 B. Private 0.163192. Hyper 0.00927474, tie 0.0463617, mean removal cost 0.04596. Mean eval 5.149 vs bank 7.399 ms. Independent teacher bank excess 0.00458591.
D PROMISING by the aligned mean gate only. Private projections lose quality when shared.
C Exact teacher structure permits denoising. The independent estimate retains all observation noise. Head removal also measures dependence on the output map.
U Exact same-byte full MHA, unknown QK, natural token prediction and cached serving.

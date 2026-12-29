# MA-043
H Shared K plus per-head input rotation preserves head utility and NLL against independent heads at lower bytes.
T Seeds [43011, 43012, 43013]. K excess NLL 0.000727942 at 3584 B vs bank 0.00202315 at 4224 B. Private 0.0626435. Hyper 0.0061412, tie 0.0336651, mean removal cost 0.06154. Mean eval 5.917 vs bank 4.225 ms. Independent teacher bank excess 0.00207261.
D PROMISING by the aligned mean gate only. Private projections lose quality when shared.
C Exact teacher structure permits denoising. The independent estimate retains all observation noise. Head removal also measures dependence on the supplied output map.
U Exact same-byte full MHA, learned readout, natural token prediction and cached serving.

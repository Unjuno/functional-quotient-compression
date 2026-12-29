# MA-044
H Shared V plus per-head input rotation preserves head utility and NLL against independent heads at lower bytes.
T Seeds [44011, 44012, 44013]. V excess NLL 0.00125226 at 3584 B vs bank 0.0031902 at 4224 B. Private 0.101574. Hyper 0.0074018, tie 0.0633289, mean removal cost 0.05394. Mean eval 4.878 vs bank 4.139 ms. Independent teacher bank excess 0.00331639.
D PROMISING by the aligned mean gate only. Private projections lose quality when shared.
C Exact teacher structure permits denoising. The independent estimate retains all observation noise. Head removal also measures dependence on the supplied output map.
U Exact same-byte full MHA, learned readout, natural token prediction and cached serving.

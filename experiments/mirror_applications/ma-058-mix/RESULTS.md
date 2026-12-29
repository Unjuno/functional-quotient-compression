# MA-058
H Head temperatures outperform equally priced Q gains.
T Seeds [58011, 58012, 58013]. Q excess NLL 0.000664457 at 3472 B vs bank 0.00254232 at 4224 B. Private 0.114725. Q scale 0.000664457, hyper 0.00203456, tie 0.00524316, mean removal cost 0.06375. Mean eval 5.036 vs bank 4.771 ms. Independent teacher bank excess 0.00259257.
D FAIL by the aligned mean gate only. Private projections lose quality when shared.
C Logit multiplication is algebraically equivalent to scalar query scaling. The independent estimate retains all observation noise. Head removal also measures dependence on the supplied output map.
U Exact same-byte full MHA, learned readout, natural token prediction and cached serving.

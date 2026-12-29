# MA-060
H Incremental rotation preserves past projections and beats hard tying within 20% of bank excess NLL.
T Seeds [60021, 60022, 60023]. QKV excess NLL 0.00836746 at 2048 B vs bank 0.00780799 at 4224 B. Private 0.322353. Free 0.00789636, tie 0.131949, mean removal cost 0.05909. Mean eval 5.288 vs bank 3.755 ms. Independent teacher bank excess 0.00763325.
D PROMISING on AM-01 only. Initial invalid rows retained. Free coefficients have lower error at 128 additional bytes. Private projections lose quality when shared.
C Exact teacher structure permits denoising. The independent estimate retains all observation noise. Head removal also measures dependence on the supplied output map.
U Exact same-byte full MHA, learned readout, natural token prediction and cached serving.

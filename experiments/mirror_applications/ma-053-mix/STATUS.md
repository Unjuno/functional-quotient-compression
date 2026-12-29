# MA-053
H Explicit angular diversity reduces aligned excess NLL relative to plain rotations.
T Seeds [53011, 53012, 53013]. QKV excess NLL 0.0127449 at 2048 B vs bank 0.00841081 at 4224 B. Private 0.174645. Plain 0.00242929, hyper 0.0216028, tie 0.0793386, mean removal cost 0.05208. Mean eval 5.595 vs bank 4.346 ms. Independent teacher bank excess 0.00781989.
D FAIL by the aligned mean gate only. Private projections lose quality when shared.
C Repelling angles can displace a good projection fit. The independent estimate retains all observation noise. Head removal also measures dependence on the supplied output map.
U Exact same-byte full MHA, learned readout, natural token prediction and cached serving.

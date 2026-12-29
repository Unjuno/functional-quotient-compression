# MA-059
H Procedural sparsity matches explicit masks at fewer bytes and improves on dense views.
T Seeds [59011, 59012, 59013]. QKV excess NLL 0.00265361 at 2048 B vs bank 0.00968944 at 4224 B. Private 0.272729. Explicit 0.00265361, dense 0.309429, hyper 0.0207574, tie 0.107529, mean removal cost 0.10571. Mean eval 5.643 vs bank 5.440 ms. Independent teacher bank excess 0.00978888.
D PROMISING by the aligned mean gate only. Private projections lose quality when shared.
C Explicit float masks cost 1024 bytes. Ordinary deterministic regeneration can match Mirror exactly. The independent estimate retains all observation noise. Head removal also measures dependence on the supplied output map.
U Exact same-byte full MHA, learned readout, natural token prediction and cached serving.

# MA-049
H Calibration pruning saves one logical head with excess NLL penalty below .01 versus unpruned views.
T Seeds [49011, 49012, 49013]. QKV excess NLL 0.0504741 at 1760 B vs bank 0.00751776 at 4224 B. Private 0.174388. All views 0.00222859 at 2048 B, fixed removal 0.0663177, pruned independent 0.0552598, mean removal cost 0.06563. Mean eval 4.022 vs bank 4.278 ms. Independent teacher bank excess 0.00723962.
D FAIL by the aligned mean gate only. Private projections lose quality when shared.
C Selection improves over dropping the last head, but each head contributes to the frozen readout. The independent estimate retains all observation noise. Head removal also measures dependence on the supplied output map.
U Exact same-byte full MHA, learned readout, natural token prediction and cached serving.

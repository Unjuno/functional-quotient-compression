# MA-535
H Rank-3 multiplicative task/layer/context programs reduce unseen causal delta NMSE by 10% vs best additive, pairwise or MLP at less storage than table.
T [535011, 535012, 535013]. Unseen intervention NMSE 7.46013 vs best simple 1.19401, independent stress 30.27474 vs off 1. Payload 10960 vs table 20176 B. Gate wins 0/3. Means (NMSE, bytes, ms per batch) {('off', 'aligned'): (1.0, 6164.0, 2.4542), ('off', 'stress'): (1.0, 6164.0, 2.35866), ('table', 'aligned'): (1.0, 20176.0, 2.04062), ('table', 'stress'): (1.0, 20176.0, 2.59373), ('add', 'aligned'): (1.19401, 7888.0, 2.04584), ('add', 'stress'): (1.19786, 7888.0, 2.24224), ('pair', 'aligned'): (2.63806, 14416.0, 2.17132), ('pair', 'stress'): (2.55048, 14416.0, 2.22216), ('mlp', 'aligned'): (2.18526, 11588.0, 2.37034), ('mlp', 'stress'): (2.71509, 11588.0, 2.29212), ('mirror', 'aligned'): (7.46013, 10960.0, 2.24912), ('mirror', 'stress'): (30.2747, 10960.0, 2.17712)}
D FAIL on synthetic transcoder.
C The planted CP teacher matches the student exactly in form. Independent effects cannot be inferred by this mechanism.
U Learned semantic circuits, alternative ranks and private residuals.

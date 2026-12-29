# MA-388
H Rank-two prompt shared across three positions improves joint NLL by .1 vs no latent, within .05 of explicit packet prompt and slot-specific prompts at smaller total bytes than both. Valid and covered >=.8.
T [388011, 388012, 388013]. Joint NLL rank two 1.93868, explicit 1.84685, slot 1.85542, no latent 2.81599. Coverage 0.7971. 1680 vs explicit 1776 B. Means (aligned NLL, stress NLL, valid, coverage, bytes, us per 1024) {'explicit': (1.846855, 1.860191, 0.822591, 0.822591, 1776, 132.798334), 'mirror': (1.938675, 1.918693, 0.797201, 0.797119, 1680, 121.293999), 'none': (2.815993, 2.89013, 0.440755, 0.110189, 1520, 35.680002), 'slot': (1.855421, 1.85004, 0.817627, 0.817546, 2288, 419.645)}.
D NOT ESTABLISHED on CPU.
C A shared explicit packet prompt already induces dependence. The teacher favors low rank.
U Unsupervised branch recovery and language generation.

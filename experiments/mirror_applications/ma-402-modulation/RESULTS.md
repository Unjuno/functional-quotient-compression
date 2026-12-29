# MA-402
H Selective pair mixing reduces aligned NMSE by .01 vs FiLM and residual alone, within .002 of always-on at <=85% bytes and <=25% use. Compare rank one at same selected IDs.
T [402011, 402012, 402013]. NMSE selective 1.682e-16, FiLM 0.05179, rank one 0.03673, stress 0.04832. Use 0.250, 4736 vs always 6272 B. Means (aligned NMSE, stress NMSE, active fraction, bytes, multiplies per example, ms per 16384) {'always': (1.64664e-16, 0.0482706, 1.0, 6272.0, 32.0, 1.33879), 'film': (0.0517885, 0.0512723, 0.0, 4224.0, 16.0, 0.373324), 'full': (1.19521e-15, 2.99061e-15, 1.0, 34944.0, 256.0, 0.309224), 'mirror': (1.68187e-16, 0.0483232, 0.25, 4736.0, 20.0, 0.662151), 'rank': (0.0367336, 0.041079, 0.25, 5248.0, 24.0, 0.628365), 'residual': (0.112116, 0.165164, 1.0, 2176.0, 16.0, 0.947805)}.
D PROMISING on CPU.
C The synthetic teacher uses the exact pairing. A sparse linear layer implements the same transformation.
U Learned topology and downstream models.

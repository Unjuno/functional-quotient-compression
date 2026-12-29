# MA-183
H Joint inversion of HRR bundle recovers four width-16 fillers below .001 output NMSE in quarter bundle bytes and beats independent correlation by .1.
T [183011, 183012, 183013]. Joint HRR NMSE 7.1e-12 vs independent 0.7507. Compact slots 0 at same 65536 bundle B. Full-width NMSE 460. Aligned (NMSE, microseconds) {'compact': (0.0, 120.23), 'correlation': (0.751, 1348.56), 'hadamard': (0.741, 552.95), 'jointcorrelation': (7.1e-12, 352.04), 'jointhadamard': (0.16, 365.28), 'jointmap': (0.284, 317.74), 'map': (0.747, 751.86), 'rank1': (0.0, 137.33), 'slots': (0.0, 47.33), 'untied': (0.0, 55.69)}.
D PROMISING
C Known sparse support allows exact direct packing. Dense inputs violate the assumed support and the inverse can amplify interference.
U Unknown support, learned keys and robustness to noise.

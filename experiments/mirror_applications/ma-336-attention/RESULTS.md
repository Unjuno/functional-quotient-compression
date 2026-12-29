# MA-336
H SO2 angles improve aligned NMSE by .02 vs tied and gains within .03 of independent equivariant heads and free complex multipliers, at <=40% independent equivariant bytes, max relative equivariance error <1e-5. Best single head costs .02.
T [336011, 336012, 336013]. NMSE rotation 0.02139, gain 0.24153, independent SO2 0.00000. single head penalty 0.36920. 352 vs SO2 896 B. Means (aligned NMSE, stress NMSE, relative equivariance error, single-head NMSE, ms per 768 tokens, KV bytes) {'eq': (1.4e-08, 0.565866907, 1.46e-07, 0.402150462, 1.127128666, 98304), 'free': (0.019802857, 0.761827091, 1.45e-07, 0.384975125, 1.177137333, 98304), 'full': (7.12e-07, 0.000122263, 0.00106965, 0.402152414, 0.995147999, 98304), 'gain': (0.241527597, 0.811520259, 1.43e-07, 0.274594704, 1.103668666, 98304), 'mirror': (0.021386214, 0.777482808, 1.47e-07, 0.390585393, 1.286038333, 98304), 'tied': (0.265944387, 0.932459235, 1.45e-07, 0.265944387, 1.208586999, 98304)}.
D PROMISING on CPU.
C Angle teacher favors rotations. Complex gains include rotations. Initialization and nonconvex training may obscure representational quality.
U Pretrained models and near convergence.

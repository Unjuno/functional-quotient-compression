# MA-280
H Pair scale and rotation on shared Kronecker right factors reduces aligned NMSE >=10% vs matched diagonal, within .02 of independent right factors at <=60% of their payload.
T [280011, 280012, 280013]. NMSE Mirror 0.03152, gain 0.05649, independent right 0.00000. 384 vs independent 704 B. Means (aligned NMSE, stress NMSE, ms per 2048 inputs, bytes) {'compacter': (0.05597, 0.11568, 0.0576, 768), 'gain': (0.05649, 0.55036, 0.0537, 384), 'independent': (0.0, 0.0, 0.04149, 704), 'lora': (0.27927, 0.36978, 0.02068, 2176), 'mirror': (0.03152, 0.51146, 0.09845, 384)}.
D NOT ESTABLISHED on CPU.
C A scaled rotation cannot realize general two by two shears.
U Larger blocks, pretrained adapters and private shear terms.

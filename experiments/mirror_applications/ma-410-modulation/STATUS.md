# MA-410
H Two-way token mixture lowers aligned NLL by .005 vs MHA, GQA and matched rank-six dynamic adapter. Uniform routing costs .005.
T [410011, 410012, 410013]. NLL dynamic 1.963436, MHA 1.983527, GQA 2.042165, adapter 1.966704. Collapse cost 0.02029. 1728 B. Means (aligned NLL, stress NLL, uniform NLL, bytes, MAC/token, ms per 3072) {'adapter': (1.9667039, 1.8749971, 1.9837188, 1728, 496, 3.1880367), 'gqa': (2.0421651, 1.9934461, 2.0421651, 640, 224, 2.7974773), 'mha': (1.9835269, 1.8749976, 1.9835269, 896, 288, 2.827611), 'mirror': (1.9634356, 1.8749969, 1.9837279, 1728, 496, 3.3361897)}.
D NOT ESTABLISHED on CPU.
C The teacher uses exactly two projections. Rank-six updates approximate the difference of two matrices.
U Natural text and optimized decoding.

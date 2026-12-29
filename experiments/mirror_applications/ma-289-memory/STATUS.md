# MA-289
H Joint context rotation cuts final aligned retrieval NMSE >=10% vs best of ordinary shared delta and random sign binding and stays within .05 of independent banks at <=40% state payload.
T [289011, 289012, 289013]. Final NMSE Mirror 1.10927, shared 1.52171, sign 1.16967, block 0.29308, private 0.29308. 1152 vs private 4224 B. Means (aligned NMSE, stress NMSE, aligned overwritten, untouched, ms per 128 episodes) {'block': (0.29308, 0.35385, 0.11388, 0.47237, 3.98487), 'mirror': (1.10927, 0.37128, 0.73437, 1.48412, 4.39079), 'private': (0.29308, 0.08067, 0.11388, 0.47237, 4.96623), 'read': (1.58915, 1.29536, 1.60095, 1.57733, 4.02273), 'shared': (1.52171, 1.50421, 1.49914, 1.54418, 3.91904), 'sign': (1.16967, 0.41824, 0.87325, 1.46638, 3.58331), 'write': (1.9628, 1.58939, 1.99901, 1.92674, 4.85253)}.
D FAIL on CPU.
C Pair rotations preserve the eight-dimensional occupied support. Block shifts separate it perfectly across four contexts.
U Learned dense transforms, streaming keys and optimized kernels.

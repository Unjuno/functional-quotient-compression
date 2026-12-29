# MA-310
H Rotated MIMO boundaries reduce aligned independent-input NMSE >=10% vs gain and tying while within .03 of separate heads at <=55% boundary bytes, retaining at least half separate-head replicated-input disagreement.
T [310011, 310012, 310013]. Independent NMSE Mirror 0.76881, full 0.20437, gain 0.76848, rank 0.52116. Boundary 2560 vs 8192 B, disagreement ratio 0.0242. Means (aligned independent NMSE, stress NMSE, replicated ensemble NMSE, disagreement, aligned examples/s, total bytes) {'full': (0.204368, 0.202979, 0.148947, 0.019699, 29509894.819367, 12416), 'gain': (0.768477, 0.311091, 0.077712, 0.00052, 24673252.977777, 6784), 'mirror': (0.768814, 0.409879, 0.079239, 0.000476, 22158338.439866, 6784), 'rank': (0.521161, 0.637217, 0.079612, 0.003869, 25547949.510501, 7552), 'tied': (0.768261, 0.943769, 0.078886, 0.0, 31443479.612776, 6272)}.
D FAIL on CPU.
C The shared bottleneck may mix unrelated inputs. Disagreement can reflect error.
U Natural classification, uncertainty and robustness.

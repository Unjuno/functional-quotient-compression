# MA-396
H Class pair rotations reduce held-token NLL by .01 vs plain and equal-byte gains, within .02 of independent class projections, <=50% per-token adjustment bytes including shared state.
T [396011, 396012, 396013]. Held NLL class angles 2.35299, plain 2.48538, gain 2.44760, wrong 2.49664, independent projection 2.35299. 4736 vs private 12672 B. Means (aligned held NLL, seen NLL, stress held NLL, bytes, us per 64) {'gain': (2.447604, 2.4559975, 2.4852467, 4736, 24.6633341), 'mirror': (2.3529871, 2.3805527, 2.4871978, 4736, 38.3946669), 'plain': (2.4853789, 2.4846666, 2.4786749, 4480, 8.8156679), 'private': (2.5091825, 2.3805724, 2.5204187, 12672, 41.9513344), 'project': (2.3529871, 2.3805525, 2.539591, 6272, 25.1993321), 'wrong': (2.4966411, 2.4764551, 2.4924777, 4736, 41.8916667)}.
D PROMISING on CPU.
C The teacher uses the exact class action. Private angles on held tokens remain at identity.
U Learned token codes and real semantic groupings.

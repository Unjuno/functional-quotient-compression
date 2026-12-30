# MA-428
H Eight signed Hadamard column addresses recover eight stable target sign patterns with >=99% success, within .01 of private and full bias and cheaper than both.
T [428011, 428012, 428013]. Stable recall 1.00000 vs init 0.12500, bias 1.00000. Random targets 0.00000 vs bias 1.00000. 1184 vs bias 1664 B. Gate wins 3/3. Aligned means (success, distinct majority patterns, basin intersection, collisions, max radius, bytes, steps, ms per batch) {'bias': (1.0, 8, 1.0, 0.0, 0.0937686, 1664, 11, 0.4785203), 'init': (0.125, 8, 0.0343192, 0.0, 0.6532681, 1184, 48, 1.597905), 'mirror': (1.0, 8, 1.0, 0.0, 0.0937686, 1184, 11, 0.4414153), 'private': (1.0, 8, 1.0, 0.0, 0.0937686, 8832, 11, 0.486574), 'shared': (0.0, 1, 0.0, 1.0, 0.6259926, 1152, 42.6666667, 1.4625813)}
D PROMISING on CPU for structured addressing only.
C Deterministic bias compression reproduces the same conditioned maps. Targets match the codebook exactly by construction.
U Learned addresses, alternative assignments and stability away from sampled starts.

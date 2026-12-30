# MA-609
H Shared rank4 adapter with layer and activity gains stays within .02 NMSE of independent AdapterDrop and beats plain tying by 10% at fewer bytes than independent.
T [609011, 609012, 609013]. Budget mean NMSE gains 0.03897, layer 0.04663, tied 0.20506, AdapterDrop 0.02475. Payload 4864 vs drop 6272 B. Gate wins 2/3. Means (NMSE, bytes, ms per batch) {('drop', 'aligned'): (0.0247498, 6272.0, 0.114513), ('tied', 'aligned'): (0.205056, 4736.0, 0.123711), ('layer', 'aligned'): (0.0466316, 4800.0, 0.131371), ('mirror', 'aligned'): (0.0389677, 4864.0, 0.149698), ('always', 'aligned'): (0.34921, 6272.0, 0.129481), ('off', 'aligned'): (1.0, 4224.0, 0.0663962)}
Stress NMSE {'drop': 0.2006906264772018, 'tied': 0.44742171466350555, 'layer': 0.3310327008366585, 'mirror': 0.3311552678545316, 'always': 0.41238108665371936, 'off': 1.0}
D PROMISING on synthetic residual adapters.
C Layer-only gains may explain any improvement. Independent teachers violate the shared-basis assumption.
U Transformer transfer, learned schedules and convergence.

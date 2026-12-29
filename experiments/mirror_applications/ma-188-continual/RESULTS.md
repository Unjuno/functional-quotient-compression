# MA-188
H Output pair rotations adapt skill tasks with final aligned NMSE <.01 and forgetting <=.001 at fewer bytes than LoRA and .01 gain over best gain control.
T [188011, 188012, 188013]. Final NMSE 1.5832, forgetting 0, gain -0.6471 vs best gain control. 4480 vs LoRA 6272 B. Private NMSE 1.732. Aligned (final NMSE, forgetting, train seconds) {'carry': (1.461, 1.947, 0.1732), 'frozen': (1.953, 0.0, 0.0), 'full': (7.613e-05, 0.0, 0.1665), 'gain': (0.9361, 0.0, 0.1833), 'generated': (1.948, 0.0, 0.2192), 'lora': (1.409, 0.0, 0.2375), 'mirror': (1.583, 0.0, 0.2941), 'pair': (0.9489, 0.0, 0.2379), 'reset': (1.46, 1.947, 0.1764)}.
D FAIL
C Private coordinates prevent overwriting by design. Pair rotations can invert planted rotations but cannot reorder channels.
U Unknown task IDs, non-synthetic transfer and convergence.

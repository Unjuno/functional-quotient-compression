# MA-187
H Output pair rotations adapt domain tasks with final aligned NMSE <.01 and forgetting <=.001 at fewer bytes than LoRA and .01 gain over best gain control.
T [187011, 187012, 187013]. Final NMSE 6.6302e-06, forgetting 0, gain 0.2643 vs best gain control. 4480 vs LoRA 6272 B. Private NMSE 1.528. Aligned (final NMSE, forgetting, train seconds) {'carry': (0.429, 0.5718, 0.1832), 'frozen': (0.328, 0.0, 0.0), 'full': (6.286e-05, 0.0, 0.1909), 'gain': (0.2643, 0.0, 0.1839), 'generated': (0.3266, 0.0, 0.2066), 'lora': (0.2011, 0.0, 0.2475), 'mirror': (6.63e-06, 0.0, 0.342), 'pair': (0.282, 0.0, 0.3084), 'reset': (0.4289, 0.5718, 0.2304)}.
D PROMISING
C Private coordinates prevent overwriting by design. Pair rotations can invert planted rotations but cannot reorder channels.
U Unknown task IDs, non-synthetic transfer and convergence.

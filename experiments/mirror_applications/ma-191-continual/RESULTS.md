# MA-191
H lock reduces aligned forgetting and final NMSE each by .05 vs joint without replay, maintains final NMSE below .05 at fewer bytes than private LoRA.
T [191011, 191012, 191013]. lock NMSE 0.00038458, gains vs joint 0.2995 final and 0.3996 forgetting. 4480 vs LoRA 6272 B, replay buffer 0 B. Private NMSE 1.164. Aligned (final NMSE, forgetting, train seconds) {'carry': (0.4835, 0.6443, 0.147), 'full': (0.000181, 0.0, 0.1557), 'fullReplay': (0.2443, 0.2242, 0.188), 'generated': (0.3858, 0.0, 0.15), 'joint': (0.2999, 0.3996, 0.2879), 'lock': (0.0003846, 0.0, 0.2415), 'lora': (0.238, 0.0, 0.1787), 'replay': (0.004143, 0.003676, 0.4301), 'reset': (0.4856, 0.6472, 0.1492)}.
D PROMISING
C First task can already identify the shared map up to a rotation. Locking it avoids drift without replay. This fails for independent teachers.
U Unknown task IDs, non-synthetic transfer and convergence.

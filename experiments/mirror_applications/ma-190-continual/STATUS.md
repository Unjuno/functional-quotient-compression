# MA-190
H replay reduces aligned forgetting and final NMSE each by .05 vs joint without replay, maintains final NMSE below .05 at fewer bytes than private LoRA.
T [190011, 190012, 190013]. replay NMSE 0.0047197, gains vs joint 0.2333 final and 0.3128 forgetting. 4480 vs LoRA 6272 B, replay buffer 49152 B. Private NMSE 0.6754. Aligned (final NMSE, forgetting, train seconds) {'carry': (0.3965, 0.5283, 0.1607), 'full': (0.0001847, 0.0, 0.1646), 'fullReplay': (0.2103, 0.1779, 0.225), 'generated': (0.3413, 0.0, 0.1696), 'joint': (0.238, 0.317, 0.3098), 'lock': (0.0003787, 0.0, 0.2658), 'lora': (0.2122, 0.0, 0.2338), 'replay': (0.00472, 0.004264, 0.4063), 'reset': (0.3985, 0.5311, 0.139)}.
D PROMISING
C First task can already identify the shared map up to a rotation. Locking it avoids drift without replay. This fails for independent teachers.
U Unknown task IDs, non-synthetic transfer and convergence.

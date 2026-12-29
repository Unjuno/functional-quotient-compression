# MA-197
H Projected gradients improve aligned final NMSE over autograd angles by .0001 with no extra inference bytes.
T [197011, 197012, 197013]. project NMSE 3.22049e-05 vs autograd 3.220487e-05. 4480 B inference. Adam tensor B stream 136, bank 544, reset projection 136. Private 1.5672. Aligned (final NMSE, forgetting, train seconds) {'bank': (3.22e-05, 0.0, 0.07961), 'carry': (0.4668, 0.622, 0.2589), 'frozen': (0.3033, 0.0, 0.0), 'full': (0.0001941, 0.0, 0.2012), 'generated': (0.3023, 0.0, 0.2382), 'lora': (0.1871, 0.0, 0.2667), 'mirror': (3.22e-05, 0.0, 0.2995), 'pair': (0.263, 0.0, 0.2465), 'project': (3.22e-05, 0.0, 0.06915), 'reset': (0.4754, 0.6336, 0.2335), 'stream': (1.79e-05, 0.0, 0.07208)}.
D FAIL
C Projection is the chain rule. Dropping inactive task moments also saves state without sharing. No revisit measured.
U Unknown task IDs, non-synthetic transfer and convergence.

# MA-198
H Streaming second moment halves retained Adam tensor bytes vs bank at aligned final NMSE excess <=.001 and forgetting <=.001.
T [198011, 198012, 198013]. stream NMSE 1.626229e-05 vs autograd 3.22693e-05. 4480 B inference. Adam tensor B stream 136, bank 544, reset projection 136. Private 1.5778. Aligned (final NMSE, forgetting, train seconds) {'bank': (3.227e-05, 0.0, 0.0616), 'carry': (0.3706, 0.4938, 0.1845), 'frozen': (0.3025, 0.0, 0.0), 'full': (0.0002019, 0.0, 0.2185), 'generated': (0.3008, 0.0, 0.2254), 'lora': (0.182, 0.0, 0.2632), 'mirror': (3.227e-05, 0.0, 0.3081), 'pair': (0.2616, 0.0, 0.2512), 'project': (3.227e-05, 0.0, 0.08141), 'reset': (0.3703, 0.4934, 0.1451), 'stream': (1.626e-05, 0.0, 0.07613)}.
D PROMISING
C Projection is the chain rule. Dropping inactive task moments also saves state without sharing. No revisit measured.
U Unknown task IDs, non-synthetic transfer and convergence.

# MA-202
H initial improves aligned step-eight acquisition NMSE by >=10 percent vs scalar with final NMSE excess <=.001 and equal inference bytes.
T [202011, 202012, 202013]. initial step 8 NMSE 0.0040433 vs scalar 0.0048231, Adam 0.13596. Final 2.491e-14 vs 4.691e-13. 4480 B. Private final 1.621. Aligned (final NMSE, forgetting, train seconds) {'bank': (3.133e-05, 0.0, 0.06092), 'carry': (0.3896, 0.5191, 0.127), 'diag': (2.594e-14, 0.0, 0.07813), 'frozen': (0.3007, 0.0, 0.0), 'full': (0.0002021, 0.0, 0.1429), 'generated': (0.2996, 0.0, 0.1752), 'initial': (2.491e-14, 0.0, 0.04192), 'lora': (0.191, 0.0, 0.2068), 'mirror': (3.133e-05, 0.0, 0.2341), 'momentum': (8.223e-06, 0.0, 0.0889), 'pair': (0.2587, 0.0, 0.2365), 'project': (3.133e-05, 0.0, 0.05683), 'reset': (0.3895, 0.5191, 0.1377), 'scalar': (4.691e-13, 0.0, 0.06767), 'stream': (1.699e-05, 0.0, 0.09421)}.
D PROMISING
C Normalizing pair energy matches the planted rotation geometry. Step-size calibration and momentum lag can change the early ranking.
U Unknown task IDs, non-synthetic transfer and convergence.

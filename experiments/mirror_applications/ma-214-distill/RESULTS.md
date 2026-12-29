# MA-214
H Aligned JS error AUROC beats own entropy by .01 and within .02 of independent JS at fewer bytes.
T [214011, 214012, 214013]. JS AUROC 0.55462, entropy 0.65241, independent gap 0.07671. Aligned (member KL, ensemble KL, JS, expected ECE, inference microseconds) {'full': (1.328, 0.522, 0.3494, 0.1398, 2979.8), 'gain': (1.33, 1.273, 0.008925, 0.3143, 3114.1), 'heads': (1.008, 0.7303, 0.1173, 0.2214, 2877.7), 'mirror': (1.072, 1.054, 0.007897, 0.2902, 3478.6), 'pooled': (0.8964, 0.8964, 0.0, 0.263, 700.4), 'rank': (1.114, 1.034, 0.03185, 0.2833, 3203.2), 'single': (0.6157, 0.6157, 0.0, 0.2018, 708.9), 'temp': (1.46, 1.434, 0.0009571, 0.3311, 2766.2)}.
D FAIL
C Shared weights couple bootstrap fits. Differences in overfitting can alter ensemble error.
U Real labels, LM drafting and convergence.

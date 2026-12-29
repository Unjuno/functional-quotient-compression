# MA-382
H Signed code synthesis has NMSE within .01 of signed full product mixture, improves by .05 vs nonnegative and factor arithmetic, <=40% full factor bank bytes. Composition relative error <1e-5 versus mixing decoded sources.
T [382011, 382012, 382013]. Signed code NMSE 1.665e-14, full 1.097e-14, factor 2.47799, stress 0.84818. 1280 vs full 4736 B. Max code composition discrepancy 1.2067420129824313e-07. Means (aligned NMSE, stress NMSE, interference, bytes, us per 4096) {'compiled': (1.09678e-14, 4.81359e-15, 0.0, 16512.0, 21.2233), 'factor': (2.47799, 4.92728, 1.55362, 4736.0, 27.1823), 'full': (1.09678e-14, 4.81359e-15, 0.0, 4736.0, 24.7833), 'mirror': (1.66485e-14, 0.848176, 9.53391e-08, 1280.0, 31.4197), 'positive': (0.145748, 0.491812, 0.0, 4736.0, 23.767)}.
D NOT ESTABLISHED on CPU.
C Projection is linear. Signed full mixing already solves the aligned task. Nonnegative mixtures can also span signed targets when sources are redundant.
U Real LoRA bases, nonlinear transfer and robustness.

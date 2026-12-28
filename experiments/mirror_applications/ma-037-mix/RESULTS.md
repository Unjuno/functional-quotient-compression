# MA-037
H Layer-specific rank rotations preserve final stack outputs when supplied a common adapter template.
T 37011–13 aligned MSE 3.098e-7 vs free 5.935e-7, hyper 4.632e-6 and bank .000124. Adapter 1184 vs bank 8320 B. Full 33952 vs 41088 B. Mean eval .502 vs 1.426 ms. Private .02160 vs bank .000137.
D PROMISING only on the aligned stack. Timing too short to infer speed.
C Exact template denoises layer updates. Constrained two-coefficient regression can recover the same angles.
U Learned layer templates and sequential training interference.

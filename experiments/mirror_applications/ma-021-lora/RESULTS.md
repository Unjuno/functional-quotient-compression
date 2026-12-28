# MA-021
H A single input rotation per task beats a linear factor generator for aligned LoRA deltas.
T 21011–13. Aligned MSE Mirror 4.024e-6 vs free 6.001e-6, hyper 1.064e-4 and independent 7.583e-4. Adapter bytes 1184, 1216, 1728 and 8320. Mean eval .747 ms vs bank .324 ms. Private MSE .12296 vs .000769 bank.
D PROMISING for known aligned templates. Same-byte scalar gate .01551. No private transfer.
C Exact noisy teacher prior and unit-circle normalization denoise eight angles. A generic constrained projection can implement the same operation.
U Learning the shared template from tasks, unknown transformations and LM utility.

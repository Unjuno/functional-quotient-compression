# MA-386
H Soft task-free prompt code mixtures lower aligned NMSE by .05 vs hard and uniform within .02 of full soft using <=65% full bytes. Dominant routing agreement >=.85.
T [386011, 386012, 386013]. NMSE soft codes 0.006137, hard 2.320799, full 0.005868, int8 0.005915. Agreement 0.83789. 2688 vs full 5248 B. Means (aligned NMSE, oracle routing NMSE, dominant agreement, stress NMSE, bytes, us per 2048) {'full': (0.00586787, 0.0, 0.837891, 8.98746e-08, 5248.0, 523.475), 'hard': (2.3208, 2.29412, 0.837891, 1.35606, 2688.0, 764.301), 'int8': (0.00591534, 3.87926e-05, 0.837891, 3.3345e-05, 2240.0, 506.445), 'mirror': (0.00613722, 0.000416872, 0.837891, 0.403002, 2688.0, 540.709), 'uniform': (0.790059, 0.790059, 0.0569661, 0.75629, 1664.0, 115.735)}.
D NOT ESTABLISHED on CPU.
C The target uses soft mixtures. Row quantization preserves the same routing without assuming low rank.
U Learned prompts and natural inputs.

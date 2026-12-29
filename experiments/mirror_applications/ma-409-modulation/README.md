# MA-409 | Conditional kernel compression

PA66 motivates mixing kernels once per input. Freeze the same router for every method. Stack each length-three kernel as a 24 by 8 matrix. Use the first two matrices as anchors. Estimate one rotation per output pair by the angle of the summed dot and oriented cross products, or use least-squares gains. Compare global SVDs of the flattened bank. Stress removes shared geometry.

Run python source/bench.py development then fresh using single-threaded NumPy. Timing includes bank reconstruction, router, windows, kernel synthesis and valid convolution. MACs count dense products, excluding elementwise and trigonometric operations. The deployment payload includes all coefficients and the alternating ID rule. Effective rank uses singular values normalized to unit sum.

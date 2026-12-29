# MA-237
H Verified Tensor Core tiled execution reduces latency 10 percent vs flat shared at NMSE <1e-5 and <=20 percent independent bytes.
T [237011, 237012, 237013]. CPU layout only. Worst tiled NMSE 1.024e-07, 33024 vs 262272 B. No Tensor Core hardware timing. Aligned (us, logical output MB/s) {'flat': (2207.187, 194.41), 'full': (1347.157, 212.32), 'gain': (769.474, 367.71), 'tile': (20866.456, 12.74)}.
D NOT ESTABLISHED on CPU.
C Flat shared weights have identical storage. Tiling adds padding for short batches.
U Verified Tensor Core execution and GPU throughput.

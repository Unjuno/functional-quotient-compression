# Butterfly logical heads
PA21 motivates a product of sparse orthogonal factors. Each stage rotates four channel pairs at increasing strides. The single-stage ablation tests whether wider mixing helps. Compare to hard tying, rank-one input and output modulation, two KV groups and four independent heads. All weights train jointly. The GQA control expands its grouped weights before dense projection for a common implementation. Timings and MACs represent that implementation only. No optimized GQA speed or KV cache claim.

Run PYTHONPATH=source python source/bench.py development then fresh using CPU PyTorch. Timing includes weight reconstruction. Collapse repeats the best single trained head in all roles as a diagnostic.

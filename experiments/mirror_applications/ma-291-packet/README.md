# Fast packet plan
PA25 and PA10 motivate a context summary and shared random input for parallel slots. Eight rounded noisy observations write a sine and cosine sum. Cartesian control writes sum and count. Histogram uses its most frequent bin. Static fixes center zero. Random input samples uniformly across paths. Decode all slots from the same sampled branch. Exact path cross entropy averages over the true support. Stress uses two antipodal centers for both context and labels. Timings include writing, probabilities and seeded sampling. The batch payload includes the plan state, with RNG seed in its header.

Run OPENBLAS_NUM_THREADS=1 PYTHONPATH=source python source/bench.py development then fresh. This is an analytic circular-statistics toy, with no neural training.

## Post-hoc boundary check
Run python source/diagnostic.py. WRAP.txt records seed, number of contexts with observed token range above eight, and Cartesian minus circular joint NLL inside and outside that subset. This heuristic isolates likely wraparound cases. The mean advantage is 4.27 to 4.42 nats inside and below 0.06 outside. No change to decision or training conditions.

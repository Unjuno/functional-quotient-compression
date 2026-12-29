# MA-377 | Matched architecture generators

PA62 and PA05 motivate predicting a compact correction from a child descriptor. Both generators map centered scalar width through two hidden units to 32 scale and offset coefficients. Sine learns two frequency and phase pairs. The control uses tanh with identical starting parameters. Compare against independent FiLM lookup, plain shared slices and seven separate specialist networks.

Run python source/bench.py development then fresh with single-threaded CPU PyTorch. Training and bank bytes repeat across widths. Generator size is the difference from the plain bank. MACs in the CSV cover projections. Both generators add 66 MACs per batch plus activation and FiLM operations. Latency includes generation. Rank agreement compares each seed's seven held-out child errors with the independent specialist ordering. Independent networks see the same batches and step counts.

# MA-535

Run PYTHONPATH=source python -m unittest discover -s tests then python source/bench.py development and fresh in a scratch copy with CPU PyTorch.

Each layer site applies a fixed residual linear transform to Gaussian inputs. A shared random ReLU top-four transcoder models the MLP. Modulate its feature activations by 1 + program coefficient. Predict the change in decoded output relative to the untouched site. The test checks equivalence to subtracting both forward passes. Training sees only decoded changes. The table has zero fallback on unseen triples. The pairwise model sums three pair tables. The MLP uses summed one-hot projections. Timing includes all 36 held-out triples, loaded parameters, intervention only. MACs per triple count dense matrix products, excluding indexing, additions and selection. CP multiplications are separate. All methods except off take 500 full batch steps.

Aligned targets deliberately favor the CP prior. Independent stress targets share no program across combinations. These random sites test program composition only, without a learned language model or semantic annotations.

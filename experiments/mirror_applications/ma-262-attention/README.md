# Logical head utility
PA17 motivates per-head input and output gains applied as a rank-one mask to each shared projection. Compare pairwise gains and rotations at equal bytes. All arms use four causal heads with identity output projection. The ablation repeats each trained head across all roles and takes the most favorable held-out loss for collapse. This is a diagnostic, with no subsequent tuning.

Run PYTHONPATH=source python source/bench.py development then fresh with PyTorch CPU. Wall time includes materializing effective weights each forward. MACs cover dense projections and score and value products. Weight modulation multiplies reported separately.

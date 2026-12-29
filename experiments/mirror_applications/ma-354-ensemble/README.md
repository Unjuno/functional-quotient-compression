# MA-354 | Selective ensemble evaluation

PA41 motivates multiplicative factors. Each member rescales input features before a shared projection. Compute a first pair, then route one third of a batch to six additional members. Compare disagreement with entropy of the pair mean, seeded random allocation and fixed counts. The random policy uses a reproducible positional sample independent of targets. No optimization updates.

Run python source/bench.py development then fresh with CPU PyTorch. The fixed header includes policy, quota and random seed. Only deployed factors are paid. Timing includes routing and subset execution. MACs count projections only. Expected top-label calibration compares confidence to true probability of the selected class in 15 equal bins. The aligned eight-member teacher is an oracle and stress uses new factors.

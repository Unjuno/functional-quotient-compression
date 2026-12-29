# MA-390 | Collision-dependent rotations

PA58 motivates a shared component pool and per-token mixing. Token IDs are grouped in ascending order by primary bucket, with 16 buckets of each occupancy. No mapping table is required. Two angles rotate adjacent feature pairs within each half. Compare two scalar gains, two component coefficients including a second hash, hard sharing, rank-two residuals and a full table. Only the fixed readout is shared with the teacher.

Run python source/bench.py development then fresh on CPU PyTorch. The objective is in-vocabulary soft-label NLL, with fresh worlds and no held-out token claim. Compare methods within each stratum because teacher entropy can differ. MACs count dense matrices. Timing covers indexing, transforms and readout. The executable payload includes the frozen readout and deterministic indexing metadata.

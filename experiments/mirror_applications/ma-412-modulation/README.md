# MA-412 | Signed binding with sparse correction

PA11 motivates a reproducible sign mask and PA78 motivates sparse refinement. Start with a frozen linear projection and one mask per supplied role. Fit residuals on training examples. Keep four disjoint directed entries by absolute magnitude, clipping coefficients to unit magnitude. Each selected feature is used at most once. Compare the unrefined model, least-squares channel gains, rank-one SVD and full residuals.

Run python source/bench.py development then fresh with single-threaded NumPy. Fit time covers all controls together. The deployment header includes the seed and shapes. Each sparse entry costs two uint8 indices and one float32 coefficient. Forward timing includes sign regeneration, projection and indexed updates.

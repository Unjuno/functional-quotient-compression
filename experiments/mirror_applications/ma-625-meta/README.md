# MA-625

CPU PyTorch and NumPy. Run PYTHONPATH=source python -m unittest discover -s tests then python source/bench.py development and fresh in a scratch copy.

A shared tanh map of 4 inputs yields 12 features. The aligned teacher projects these to four orthogonal directions scaled by 0.5 before drawing Gaussian coefficients. Stress uses all twelve directions with equal prior total variance. Noise standard deviation is .15. Exact Gaussian conditioning uses eight noisy observations per task. Evaluate marginal NLL and central 90% coverage on 32 new observations for each of 256 tasks.

Mirror knows the planted subspace. Point drops posterior uncertainty. Diagonal drops covariance off-diagonals. Full uses a 12-dimensional isotropic prior. Rankone uses Gaussian multiplicative output weights scaled to match the aligned marginal prior variances, a linear-output analogue only. CNP trains a mean-pooled context encoder and Gaussian decoder on independent samples. It does not receive the teacher feature map. No gradient training for analytic controls.

Model bytes include both CNP stages or analytic feature maps. Each task record is fixed length FP32. Covariance uses packed lower triangles. Importantly, loaded timings and MACs per query exclude context inference and posterior expansion. No joint trajectory calibration claim.

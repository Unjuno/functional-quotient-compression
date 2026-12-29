# Predicting intrinsic coordinates
PA33 motivates a seeded adaptation basis and PA31 motivates task inference. Training IDs and single-task weight matrices are supplied. Compare direct least squares to nearest-centroid selection and posterior averaging. Only the oracle receives IDs at inference. For direct and constant predictors, ID accuracy is an offline nearest-code diagnostic using the reference bank, excluded from serving time and bytes. Routing error measures deviation from oracle predictions. Representation error is the oracle residual. Their cross term completes the NMSE identity.

Run OPENBLAS_NUM_THREADS=1 PYTHONPATH=source python source/bench.py development then fresh. Timings include coordinate projection and application. The regenerated basis cache is separate.

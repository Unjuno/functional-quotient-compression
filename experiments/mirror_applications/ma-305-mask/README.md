# Soft supermask paths
PA31 and PA28 motivate testing soft masks against effective weight interpolation. Fit each angle by maximizing endpoint logit alignment across rows. The final endpoint can have reconstruction error. Only the two supplied endpoints enter fitting. Interior output NMSE excludes both endpoints. First differences include them. The same input batch is used throughout. Linear mask mixing commutes with multiplication by the fixed backbone. Each run checks this against stored effective weights, which can omit the backbone entirely.

Run OPENBLAS_NUM_THREADS=1 PYTHONPATH=source python source/bench.py development then fresh. MACs cover application. Time includes reconstruction.

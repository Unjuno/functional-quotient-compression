# MA-630

Run PYTHONPATH=source python -m unittest discover -s tests then python source/bench.py development and fresh in a scratch copy with CPU PyTorch and NumPy.

Fit eight primitive residual matrices separately by least squares then extract a shared basis with uncentered SVD. No fitting uses pairs. All 56 ordered distinct primitive pairs are tested on 256 new inputs. Midpoint alone uses an interpolation target. All other rows use true sequential composition. Order gap measures reversed target mismatch. Normalization uses each target's residual energy.

Delta and product store raw matrices. Sequential and reverse decode the bank once and apply two maps. Mirror adds codes before a single decode. Setup MAC covers the full bank or all pairs. Timing includes setup. Exact arithmetic requires a cross term for composition.

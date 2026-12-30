# MA-609

Use CPU PyTorch and NumPy. Run PYTHONPATH=source python -m unittest discover -s tests then python source/bench.py development and fresh in a scratch copy.

Four frozen nonlinear residual layers always run. Retain only the last k adapters. Fit against the same full teacher with equal exposure to k=1,2,3,4. Always trains independent adapters with no dropping. Drop trains independent adapters with dropping. Tied uses one pair of matrices. Layer adds one gain vector per layer and mirror also multiplies by a vector indexed by k. Off has no adapters. Initial matrices match among tied variants. Teacher gains may be negative.

Error is MSE divided by teacher change energy relative to off. Curves, seconds and adapter MACs follow increasing k. Shared deployment stores all budgets together. MACs exclude scalar scaling, nonlinearities and up to eight gain multiplies per active adapter. CPU loaded timing covers 512 queries.

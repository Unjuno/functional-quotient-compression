# Monarch expert residuals
PA24 and PA21 motivate comparing two stages of block products separated by a shuffle against butterfly rotations. The latter also learn a gain per pair per stage to match storage. Rank two and Monarch add residuals with zero second factors. All three compact arms start at the same tied function. Each uses 64 floats per role. Time includes routing, selection and transformation. Dense MACs exclude BOFT scalar multiplies reported separately. Collapse retains router confidence while forcing each expert in turn and reports the lowest error.

Run PYTHONPATH=source python source/bench.py development then fresh with CPU PyTorch. No optimized kernel or capacity claim.

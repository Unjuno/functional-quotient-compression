# Fast factor composition
PA23 motivates a sum of two Kronecker products. Share slow matrices across the grid. Direct split indexes the left vector by row and the right by column. Mirror rotates pairs of shared vector entries per axis. Gain scales the same pairs. Independent fast factors have no diagonal addresses, so use the mean of six incident observed maps as fallback. Fit only off-diagonal cells. Report held-out and seen errors separately.

Run PYTHONPATH=source python source/bench.py development then fresh on CPU PyTorch. Timing includes reconstruction and all dense applications. MAC count covers dense applications only.

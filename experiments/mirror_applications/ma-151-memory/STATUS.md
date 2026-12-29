# MA-151
H Rank-four sparse overlay preserves changed-row recall within .01 of full with smaller payload than exact row replacement and improves rank one by .02.
T [151011, 151012, 151013]. Changed recall 98.698% vs full 98.698%, gain 9.115% vs rank one. 34464 vs exact replacement 41120 B. Original 99.512% vs full 99.512%. Private changed 90.495% vs full 99.089%. Aligned queries/s {'mirror': 2201413, 'full': 2983510, 'long': 3307777, 'replay': 2957709, 'rank1': 2726647, 'map': 1975849, 'walsh': 1982221}.
D PROMISING on aligned.
C Standard truncated SVD is identical. Reference keys already contain part of each changed key.
U Learned writes, sequential interference and independent values.

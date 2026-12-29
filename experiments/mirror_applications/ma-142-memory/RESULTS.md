# MA-142
H Two bytes per role preserve recall within .01 of lookup at fewer bytes and beat shift-only and binding by .02.
T [142011, 142012, 142013]. Aligned recall 96.810% vs full 96.810%, gain 59.863% vs best simple, 32904 vs 33408 B. Private recall 2.376% vs full 96.338%. Aligned queries/s {'mirror': 3603114, 'full': 3366317, 'lookup': 3090786, 'shift': 3630454, 'map': 2846438, 'walsh': 2311757}.
D PROMISING on aligned.
C Ordinary affine indexing is identical. This only compresses structured address metadata over shared keys.
U Learned correspondences, independent values and task recall.

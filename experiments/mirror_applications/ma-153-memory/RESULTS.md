# MA-153
H Shared slot values and role masks preserve joint row and exact value recall within .01 of packed lookup, save bytes and beat tied or binding by .02.
T [153011, 153012, 153013]. Aligned joint recall 95.915% vs lookup 95.915%, gain 71.794% vs best simple, 33952 vs 36992 B. Private row 96.029%. Private joint recall 24.023% vs lookup 96.029%. Aligned queries/s {'mirror': 3132403, 'full': 2877148, 'lookup': 2895107, 'tied': 2651433, 'map': 1944033, 'walsh': 2010458}.
D PROMISING on aligned.
C Ordinary XOR delta coding is equivalent. Exact 64-bit matching compounds bit errors in superposition.
U Learned correspondences, independent values and task recall.

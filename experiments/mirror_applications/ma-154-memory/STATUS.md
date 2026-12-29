# MA-154
H Float output gates preserve aligned full recall within .01 and beat packed signs by .02 with fewer bytes than independent heads.
T [154011, 154012, 154013]. Aligned recall 94.157% vs full 94.157%, gain -3.809% vs packed signs, 50304 vs 98432 B. Private recall 26.790% vs full 96.484%. Aligned queries/s {'mirror': 2258384, 'full': 2325006, 'tied': 2374459, 'diag': 2340631, 'map': 2356899, 'walsh': 1677039}.
D FAIL on aligned.
C Exact projection also scales the query noise. Packed signs may improve ranking by avoiding noise amplification.
U Learned correspondences, independent values and task recall.

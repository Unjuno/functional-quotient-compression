# MA-489
H Pruning 32 learned atoms to 12 reduces test MSE by 10% vs 12 from scratch and random pruning at <=70% of unpruned bytes.
T [489011, 489012, 489013]. MSE 0.0139027 vs small 0.0107514, random 0.0246113, full 0.000193059. 5760 vs full 10880 B. Gate wins 1/3. Means (MSE, stress MSE, bytes, fit and inference ms per 256 tasks) {'full': (0.000193059, 0.0148202, 10880.0, 34.1705, 0.154303), 'small': (0.0107514, 0.107171, 5760.0, 27.3828, 0.187741), 'random': (0.0246113, 0.113743, 5760.0, 45.9674, 0.147657), 'mirror': (0.0139027, 0.10806, 5760.0, 45.3251, 0.157097), 'dense': (0.000917875, 0.000868385, 65664.0, 0.0279697, 0.0888307)}
D FAIL on CPU under fixed rounds.
C Energy pruning can discard useful atoms. Relative to small the first seed wins and the other two lose. Initialization and task sampling vary together.
U Multiple starts per world and matched training compute.

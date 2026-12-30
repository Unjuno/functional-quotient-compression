# MA-443
H Support encoder meta-fit through one step lowers query MSE by 5% vs encoder alone and MAML constant and comes within 10% of ridge.
T [443011, 443012, 443013]. MSE 0.99334 vs encoder 1.54096, MAML 2.36369, ridge 0.05106. 448 vs ridge 384 B. Gate wins 0/3. Means (MSE, stress MSE, bytes, support MAC per task, adaptation ms per 512) {'maml': (2.3636859346988874, 2.3934652677375707, 400, 576, 0.12072666656119206), 'encoder': (1.5409620182250048, 1.7049558893161487, 448, 560, 0.10912033326349047), 'ablate': (2.0313229689635315, 2.372462026267808, 448, 560, 0.10485333329294615), 'ridge': (0.05106246609314824, 1.2286490475180174, 384, 672, 0.3012890000870054), 'mirror': (0.9933431677723099, 1.294180140523997, 448, 624, 0.16362166661565425)}
D FAIL on CPU.
C Ridge explicitly uses task-specific feature covariance. One gradient step only partially corrects for it.
U Nonlinear backbones and longer adaptation budgets.

# MA-339
H Aligned mean plus two task PCA directions reduces mean task NMSE by .01 vs aligned mean, TIES, unaligned PCA and rank-one per-task residual, at <=45% bank bytes. Worst task NMSE below .05.
T [339011, 339012, 339013]. Aligned PCA NMSE 0.00332, unaligned 0.47984, TIES 0.37824, private rank three 0.10737. Worst 0.00565. 9408 vs bank 24704 B. Means (aligned NMSE, stress NMSE, bytes, ms per bank forward) {'full': (0.0, 0.0, 24704, 0.530871), 'mean': (0.159054, 0.248535, 3200, 0.509749), 'mirror': (0.00332, 0.176767, 9408, 0.46946), 'one': (0.139596, 0.218346, 4992, 0.439287), 'raw': (0.716201, 0.740496, 3200, 0.540606), 'three': (0.107368, 0.165859, 8576, 0.409895), 'ties': (0.378237, 0.99707, 3200, 0.41829), 'unaligned': (0.479842, 0.531806, 9408, 0.434755)}.
D PROMISING on CPU.
C Aligned PCA exactly implements this View. The teacher favors shared rank two. Mean and TIES lack task IDs.
U Learned checkpoints, unknown task selection and generalization.

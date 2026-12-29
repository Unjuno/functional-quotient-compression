# MA-287
H At four phases a shared cyclic template plus output rotations cuts aligned NMSE >=10% vs phase only and gain and stays within .05 of ordinary c3LA at <=40% bytes.
T [287011, 287012, 287013]. Four phases NMSE Mirror 0.07094, phase 0.07297, gain 0.07903, ordinary c3LA 0.00009. 1284 vs private 4224 B. Means (aligned NMSE 1/2/4, stress NMSE at 4, aligned ms per 1024 inputs at 4) {'gain': ([0.77108, 0.53309, 0.07903], 0.68953, 0.05), 'mirror': ([0.76991, 0.52863, 0.07094], 0.68478, 0.0764), 'phase': ([0.77343, 0.5324, 0.07297], 0.76349, 0.0367), 'private': ([0.74669, 0.4934, 9e-05], 9e-05, 0.0178), 'tied': ([0.9322, 0.86066, 0.73128], 0.77348, 0.02)}.
D NOT ESTABLISHED on CPU.
C Offset alignment supplies task structure. Phase-one estimates of the output transforms may transfer poorly to later blocks.
U Learned offsets, pretrained models and chain resets.

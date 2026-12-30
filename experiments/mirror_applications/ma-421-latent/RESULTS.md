# MA-421
H Local Fourier codes halve odd-sample MSE vs equal-byte global codes, with zero spill outside swapped tiles.
T [421011, 421012, 421013]. Local vs global MSE 0.001113 vs 0.274911, stress 0.280956 vs 0.001118. Both 132.0 B/signal. Outside change 0.0. Ordinary local Fourier equivalent. Swapped MSE 0.001138. Means (aligned MSE, stress MSE, total bytes, aligned microseconds per 32 signals, MAC) {'global32': (0.2749111761418936, 0.0011184371338227126, 4224, 173.2756666115165, 262144), 'global4': (1.0043308824381199, 0.8856982911898409, 640, 42.6196666770314, 32768), 'global64': (0.04348732867081715, 0.0013445692991018066, 8320, 340.77433341887325, 524288), 'local2': (0.5261180607513692, 0.5506373519173665, 2176, 22.141333374747774, 16384), 'local8': (0.0013437254975277404, 0.25982140457942277, 8320, 28.17600000071252, 65536), 'mirror': (0.0011128941447467024, 0.28095649750991564, 4224, 24.568666617597046, 32768)}
D PROMISING for locality on CPU only.
C Exact partition and frequency match can explain the win entirely.
U Unknown boundaries, learned synthesis and real signals.

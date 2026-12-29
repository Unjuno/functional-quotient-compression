# MA-256
H Fourier phase powers at 8 tasks cut aligned NMSE 25% vs random unitary and 10% vs Walsh at <=30% independent bytes.
T [256011, 256012, 256013]. 8 tasks NMSE Fourier 3.9999, random 3.5519, Walsh 6.8094. 16512 vs independent 65664 B. Composition error 3e-08. Means (aligned NMSE for 1/2/4/8/16, stress at 8, aligned ms at 8) {'fourier': ([0.0, 0.5071, 1.4827, 3.9999, 8.9362], 3.8522, 0.3674), 'independent': ([0.0, 0.0, 0.0, 0.0, 0.0], 0.0, 0.0358), 'random': ([0.0, 0.5037, 1.5574, 3.5519, 7.2898], 3.5142, 0.7235), 'walsh': ([0.0, 0.9643, 2.952, 6.8094, 14.7523], 7.0255, 0.093)}.
D FAIL on CPU.
C Independent input coordinates prevent phase cancellation even with repeated weights. Powers alias after eight.
U Correlated inputs and explicit subspace projection.

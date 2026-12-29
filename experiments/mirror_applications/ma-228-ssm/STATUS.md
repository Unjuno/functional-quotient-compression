# MA-228
H Aligned NMSE below 1e-6 with quarter state vs separate pairs and .01 improvement vs best single trace.
T [228011, 228012, 228013]. Aligned NMSE 0, 152 vs basis 168 B. State 8192 vs full 32768 B. Private 0.7519. Aligned (NMSE, ms, effective state MB/s) {'basis': (0.0, 2.997, 358.72), 'full': (0.0, 3.234, 1313.48), 'long': (0.569, 2.227, 238.76), 'mid': (0.2852, 2.363, 225.32), 'mirror': (0.0, 3.45, 316.9), 'short': (0.2431, 2.845, 191.7)}.
D PROMISING for planted structure.
C Ordinary shared basis uses identical state. Complementary weights save only 16 bytes.
U Learned dynamics, fused kernels and end-to-end tasks.

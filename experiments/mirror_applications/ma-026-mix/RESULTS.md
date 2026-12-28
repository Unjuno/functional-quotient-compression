# MA-026
H Convex constraints improve aligned recovery over unrestricted and affine fits.
T 26011–13. Aligned MSE in 1e-5 units compressed simplex 1.637, native simplex 1.637, affine 1.907, dense 2.184, top two 172.31. Adapter 1376 vs full simplex 1408 B. Mean eval .538 ms. Private .07726 vs bank .000737.
D PROMISING by the mean gate for constrained recovery. No Mirror-specific advantage.
C Simplex projection uses the true teacher prior. The same seven-number encoding works for ordinary simplex. Top two uses fewer bytes.
U Unknown dictionary, signed targets and deployment latency.

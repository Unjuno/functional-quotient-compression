# MA-1090 • FAIL on held wavelength centers

## H — Hypothesis
A second orthogonal realization of the same eight spectral kernel atoms improves held-center DOFA kernel RMSE and downstream F1 over comparable compressed stems while shrinking the native deployment.

## T — Facts
PA345 and PA344. Protocol 57c5d333, freeze 7ab61556. AVIRIS-C California fold 0 training (206 windows) and fold 4 evaluation (208 windows), first shards only, disjoint spatial blocks. 12 channels at two withheld center offsets. Seeds 90, 190 and 290 subsample training windows for the same native ridge classifier. Micro F1 across 13 date labels averaged over offsets and seeds.

| Method | F1 | Kernel RMSE | Total bytes |
|---|---:|---:|---:|
| Native | .42652 | 0 | 444740364 |
| Rank 8 | .44319 | .000681 | 349585988 |
| Free blocks | .44279 | .000647 | 349639340 |
| View | .44713 | .000654 | 349639340 |
| Linear | .51623 | .002142 | 360772004 |

The View stem cost 9318008 vs 104419032 native bytes. Total savings 21.38%. Each method ran 416 inputs with 5 tokens each and two kernel generations. Observed throughput 234 View, 195 native and 259 linear images/s. Single ordered CPU passes include differing setup costs. No speed claim. Three closed-form probes, zero gradient steps.

## D — Interpretation
FAIL. View improved over native but the equal-byte free map had lower kernel RMSE, and rank 8 trailed View by only .00394 F1. Linear interpolation had higher F1. Preserving native kernel values is an unreliable substitute for preserving classifier utility in this screen.

## C — Counter-hypothesis and descriptive follow-up
A frozen classifier may prefer its original spectral coordinates despite small input wavelength changes. In the post-result comparison fixed at f793aa17 the original central list achieved .53363 at 349761764 bytes, only 122424 bytes more than View. Linear weights with native bias scored .52468, native weights with central bias .42605. This suggests the benefit follows weights more than bias, consistent with the instrument swap observation in MA-1088. All original per-seed predictions and stem hashes reproduced. This diagnostic reuses the same test images.

## U — Unresolved
The static list is restricted to corresponding slots and does not provide arbitrary wavelength queries. Median flight calibration and FWHM table charged, no individual response curves. Kernel RMSE measures coefficient fidelity, not reconstructed reflectance. No temporal holdout, full spectral coverage, convergence or independent capacity inference.

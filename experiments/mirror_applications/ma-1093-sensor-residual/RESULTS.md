# MA-1093 • NOT ESTABLISHED

## H — Hypothesis
At a target mIoU no more than .005 below independent compiled kernels, orthogonal block Views save at least 5% of nontrunk bytes vs each simpler correction in the real pair and two synthetic conditions.

## T — Facts
PA345 and PA347. Protocol 5950abeb, freeze 98c5473b. ACG urban_lc, 242 training tiles in 18 scenes, 120 evaluation tiles in 11 other scenes. DOFA four-band kernels and one shared seven-class ridge probe fitted per condition, seeds 93,193,293. No gradient updates. Exact compiled real stems matched the native generator at every confusion entry. Real independent mIoU was .18342 Landsat and .17564 Sentinel. The two kernel vectors had cosine .93708.

| Real deployment | Rows | Sentinel mIoU | Nontrunk bytes | Total bytes | Images/s |
|---|---:|---:|---:|---:|---:|
| Native generator | 0 | .17564 | 104440868 | 444881668 | 15.70 |
| Independent compiled | 0 | .17564 | 6319732 | 346760532 | 14.64 |
| Gain | 256 | .17084 | 3964148 | 344404948 | 19.64 |
| View | 512 | .17496 | 4797188 | 345237988 | 13.67 |

These are single CPU target passes, 7800 tokens each. No speed claim. View's 512 rows cost 1573888 bytes including indices and took .00293 s to rebuild the target kernel with the map. The whole deployment saved 0.44% vs independent compiled. Quality was nonmonotone. At 64 private rows View fell from .16478 to .16234 despite lower kernel error.

![Measured curves](CURVES.png)

## D — Interpretation
NOT ESTABLISHED. Both exact instrument scores missed the .20 real support floor. The descriptive tolerance cutoff favors gain over View in bytes. At synthetic cosine 1 all methods needed zero private rows. At .5 only free blocks reached tolerance at 512 rows. Other families needed 1024. At zero the exact score .14775 was below .15 so the apparent tie success is unsupported.

## C — Counter-hypothesis
A weak exact reference and a shared classifier can hide the cost of mismatching sensor kernels. Largest energy rows need not be most relevant for the land-cover decision. Storing the two exact compiled stems already eliminates most generator overhead at this fixed catalog size.

## U — Unresolved
This grid does not establish the true minimum between budgets. No selective retraining or per-class allocation was tested. The synthetic targets measure weight similarity only. No independent hardware continuum or new archive. Generator flexibility for future instruments is lost in compiled deployments.

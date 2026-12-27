# MA-1081 · PASTIS-HD · NOT ESTABLISHED

[Primary numeric rows](RESULTS_CORE.csv) · [Paired estimates](runs/METRICS.json) · [Checks](VERIFICATION.json)

## Development and serialization

Three independent training seeds share locations and the selected budget. Optimization seconds are medians over training runs and include time sharing. Deployment is one encoder and one policy. Intervention rows reuse fitted weights. A blank development entry is an inference policy.

| Method | Dev mIoU | Head B | Total B | Median fit s | Examples | Updates | Valid pixel exposures |
|---|---|---|---|---|---|---|---|
| native | 0.278211 | 31100 | 403843852 | 21.83 | 6912 | 288 | 3944640 |
| private | 0.298450 | 123424 | 403936176 | 21.23 | 6912 | 288 | 3944640 |
| gate | 0.290804 | 43452 | 403856204 | 86.87 | 6912 | 288 | 3944640 |
| rank1 | 0.283189 | 43556 | 403856308 | 34.40 | 6912 | 288 | 3944640 |
| scalar | 0.285469 | 31252 | 403844004 | 101.34 | 6912 | 288 | 3944640 |
| common | 0.285470 | 37396 | 403850148 | 98.47 | 6912 | 288 | 3944640 |
| spatial | 0.294533 | 43540 | 403856292 | 99.92 | 6912 | 288 | 3944640 |
| view | 0.285308 | 43532 | 403856284 | 100.68 | 6912 | 288 | 3944640 |
| free | 0.283811 | 92796 | 403905548 | 41.19 | 6912 | 288 | 3944640 |
| interpolate |  | 123424 | 403936176 | 21.23 | 6912 | 288 | 3944640 |
| zero |  | 43532 | 403856284 | 100.68 | 6912 | 288 | 3944640 |
| swap |  | 43532 | 403856284 | 100.68 | 6912 | 288 | 3944640 |
| fixed |  | 43540 | 403856292 | 100.68 | 6912 | 288 | 3944640 |

## KNOWN

Includes s1-1, s1-3, s2-1, s2-3. **Below support. Descriptive only.** Strongest designated simple control is spatial. Strongest high-state reference is private.

The difference and interval are for view less the row method. Resampling is conditional on the measured geographic groups.

| Method | mIoU | Macro F1 | Difference | Paired 95% interval | Seed means |
|---|---|---|---|---|---|
| native | 0.223798 | 0.356716 | +0.002633 | -0.000838 to +0.007137 | 0.22579, 0.22185, 0.22375 |
| private | 0.233266 | 0.365707 | -0.006835 | -0.024343 to +0.009611 | 0.23676, 0.22632, 0.23672 |
| gate | 0.226496 | 0.359601 | -0.000064 | -0.005192 to +0.005372 | 0.22836, 0.22575, 0.22538 |
| rank1 | 0.225113 | 0.358668 | +0.001318 | -0.002611 to +0.005689 | 0.22551, 0.22205, 0.22778 |
| scalar | 0.226827 | 0.360550 | -0.000396 | -0.000929 to +0.000171 | 0.22995, 0.22373, 0.22680 |
| common | 0.226421 | 0.360027 | +0.000011 | -0.000410 to +0.000453 | 0.22969, 0.22348, 0.22609 |
| spatial | 0.233246 | 0.368269 | -0.006814 | -0.013224 to -0.001185 | 0.23536, 0.23080, 0.23357 |
| view | 0.226431 | 0.360010 |  |  | 0.22946, 0.22380, 0.22604 |
| free | 0.227243 | 0.361244 | -0.000812 | -0.002006 to +0.000355 | 0.22988, 0.22460, 0.22724 |
| interpolate | 0.233266 | 0.365707 | -0.006835 | -0.024343 to +0.009611 | 0.23676, 0.22632, 0.23672 |
| zero | 0.221749 | 0.354330 | +0.004682 | +0.001241 to +0.009036 | 0.22383, 0.21920, 0.22222 |
| swap | 0.225924 | 0.359384 | +0.000507 | -0.000311 to +0.001480 | 0.22890, 0.22266, 0.22621 |
| fixed | 0.234799 | 0.370119 | -0.008368 | -0.013842 to -0.002847 | 0.23862, 0.23192, 0.23387 |

### Region or event means

| Method | t31tfj | t32ulu |
|---|---|---|
| native | 0.160346 | 0.272184 |
| private | 0.161414 | 0.279869 |
| gate | 0.162553 | 0.271493 |
| rank1 | 0.161918 | 0.272395 |
| scalar | 0.161790 | 0.276175 |
| common | 0.161584 | 0.275663 |
| spatial | 0.163604 | 0.284731 |
| view | 0.161403 | 0.275745 |
| free | 0.161731 | 0.276482 |
| interpolate | 0.161414 | 0.279869 |
| zero | 0.156927 | 0.270363 |
| swap | 0.160785 | 0.275270 |
| fixed | 0.167058 | 0.285216 |

## GSD

Includes s1-2, s1-4, s2-2, s2-4. **Below support. Descriptive only.** Strongest designated simple control is spatial. Strongest high-state reference is interpolate.

The difference and interval are for view less the row method. Resampling is conditional on the measured geographic groups.

| Method | mIoU | Macro F1 | Difference | Paired 95% interval | Seed means |
|---|---|---|---|---|---|
| native | 0.190693 | 0.309750 | +0.005410 | +0.002615 to +0.008929 | 0.19228, 0.19067, 0.18913 |
| private | 0.198776 | 0.317242 | -0.002673 | -0.019334 to +0.014413 | 0.20041, 0.19691, 0.19900 |
| gate | 0.196467 | 0.314903 | -0.000363 | -0.008539 to +0.008741 | 0.19830, 0.19399, 0.19711 |
| rank1 | 0.190046 | 0.308944 | +0.006057 | +0.001845 to +0.010730 | 0.18920, 0.18967, 0.19127 |
| scalar | 0.195821 | 0.316496 | +0.000283 | -0.000304 to +0.000849 | 0.19857, 0.19423, 0.19466 |
| common | 0.196120 | 0.316946 | -0.000016 | -0.000499 to +0.000446 | 0.19842, 0.19475, 0.19519 |
| spatial | 0.200934 | 0.324110 | -0.004831 | -0.009775 to +0.000005 | 0.20260, 0.19926, 0.20094 |
| view | 0.196103 | 0.316844 |  |  | 0.19852, 0.19520, 0.19459 |
| free | 0.196644 | 0.317475 | -0.000541 | -0.001577 to +0.000510 | 0.19884, 0.19533, 0.19576 |
| interpolate | 0.205904 | 0.328599 | -0.009800 | -0.025334 to +0.006375 | 0.20874, 0.20268, 0.20629 |
| zero | 0.190294 | 0.309995 | +0.005809 | +0.002078 to +0.010184 | 0.19166, 0.18964, 0.18959 |
| swap | 0.195878 | 0.316744 | +0.000226 | -0.001069 to +0.001658 | 0.19794, 0.19494, 0.19476 |
| fixed | 0.198539 | 0.319671 | -0.002436 | -0.004822 to -0.000016 | 0.20131, 0.19736, 0.19696 |

### Region or event means

| Method | t31tfj | t32ulu |
|---|---|---|
| native | 0.146666 | 0.222314 |
| private | 0.148582 | 0.228773 |
| gate | 0.154075 | 0.224851 |
| rank1 | 0.147223 | 0.220312 |
| scalar | 0.149853 | 0.229037 |
| common | 0.150206 | 0.229163 |
| spatial | 0.152098 | 0.234459 |
| view | 0.150391 | 0.228871 |
| free | 0.149631 | 0.230195 |
| interpolate | 0.156093 | 0.235024 |
| zero | 0.144486 | 0.221944 |
| swap | 0.150551 | 0.228489 |
| fixed | 0.152869 | 0.232265 |

## SENSOR

Includes spot-1, spot-3. **Below support. Descriptive only.** Strongest designated simple control is scalar. Strongest high-state reference is free.

The difference and interval are for view less the row method. Resampling is conditional on the measured geographic groups.

| Method | mIoU | Macro F1 | Difference | Paired 95% interval | Seed means |
|---|---|---|---|---|---|
| native | 0.144261 | 0.214482 | +0.000964 | -0.002840 to +0.005284 | 0.14307, 0.14460, 0.14512 |
| private | 0.139160 | 0.206500 | +0.006065 | -0.005920 to +0.018372 | 0.13776, 0.13906, 0.14066 |
| gate | 0.143472 | 0.212774 | +0.001753 | -0.003911 to +0.008256 | 0.14095, 0.14514, 0.14433 |
| rank1 | 0.142911 | 0.212278 | +0.002314 | -0.002690 to +0.007904 | 0.14253, 0.14377, 0.14243 |
| scalar | 0.145350 | 0.213325 | -0.000125 | -0.000895 to +0.000667 | 0.14347, 0.14679, 0.14579 |
| common | 0.145126 | 0.213379 | +0.000099 | -0.000317 to +0.000477 | 0.14321, 0.14648, 0.14569 |
| spatial | 0.144678 | 0.210895 | +0.000546 | -0.002758 to +0.004275 | 0.14256, 0.14667, 0.14480 |
| view | 0.145225 | 0.213469 |  |  | 0.14341, 0.14636, 0.14590 |
| free | 0.144193 | 0.212499 | +0.001032 | +0.000004 to +0.002239 | 0.14249, 0.14502, 0.14507 |
| interpolate | 0.139160 | 0.206500 | +0.006065 | -0.005920 to +0.018372 | 0.13776, 0.13906, 0.14066 |
| zero | 0.143067 | 0.213779 | +0.002158 | -0.002416 to +0.007503 | 0.14249, 0.14284, 0.14387 |
| swap | 0.144760 | 0.213003 | +0.000465 | -0.000052 to +0.001011 | 0.14316, 0.14581, 0.14531 |
| fixed | 0.144862 | 0.209953 | +0.000363 | -0.003813 to +0.004178 | 0.14160, 0.14815, 0.14484 |

### Region or event means

| Method | t31tfj | t32ulu |
|---|---|---|
| native | 0.123677 | 0.159750 |
| private | 0.116718 | 0.155898 |
| gate | 0.121985 | 0.159461 |
| rank1 | 0.122666 | 0.157605 |
| scalar | 0.123653 | 0.161638 |
| common | 0.123603 | 0.161375 |
| spatial | 0.124625 | 0.160030 |
| view | 0.123960 | 0.161223 |
| free | 0.123452 | 0.159604 |
| interpolate | 0.116718 | 0.155898 |
| zero | 0.121687 | 0.159046 |
| swap | 0.123429 | 0.160894 |
| fixed | 0.125814 | 0.158811 |

## BOTH

Includes spot-2, spot-4. **Below support. Descriptive only.** Strongest designated simple control is spatial. Strongest high-state reference is free.

The difference and interval are for view less the row method. Resampling is conditional on the measured geographic groups.

| Method | mIoU | Macro F1 | Difference | Paired 95% interval | Seed means |
|---|---|---|---|---|---|
| native | 0.145009 | 0.215261 | +0.001473 | -0.003031 to +0.006504 | 0.14514, 0.14459, 0.14530 |
| private | 0.139160 | 0.206000 | +0.007322 | -0.004237 to +0.019777 | 0.13788, 0.13952, 0.14008 |
| gate | 0.141598 | 0.209524 | +0.004885 | -0.002708 to +0.013636 | 0.13807, 0.14449, 0.14224 |
| rank1 | 0.141749 | 0.210562 | +0.004734 | -0.002732 to +0.012868 | 0.14157, 0.14346, 0.14022 |
| scalar | 0.146448 | 0.212991 | +0.000034 | -0.000932 to +0.000960 | 0.14518, 0.14764, 0.14652 |
| common | 0.146035 | 0.213363 | +0.000447 | -0.000355 to +0.001228 | 0.14481, 0.14770, 0.14560 |
| spatial | 0.146833 | 0.213392 | -0.000351 | -0.003120 to +0.002631 | 0.14564, 0.14753, 0.14733 |
| view | 0.146482 | 0.213673 |  |  | 0.14496, 0.14799, 0.14650 |
| free | 0.143560 | 0.210123 | +0.002922 | +0.001287 to +0.004727 | 0.14230, 0.14470, 0.14368 |
| interpolate | 0.131537 | 0.195786 | +0.014945 | +0.001948 to +0.029074 | 0.13043, 0.13199, 0.13219 |
| zero | 0.144243 | 0.215388 | +0.002239 | -0.003277 to +0.008480 | 0.14425, 0.14375, 0.14473 |
| swap | 0.145162 | 0.212893 | +0.001320 | -0.000088 to +0.002857 | 0.14411, 0.14666, 0.14472 |
| fixed | 0.147568 | 0.212783 | -0.001086 | -0.005198 to +0.002176 | 0.14599, 0.14985, 0.14687 |

### Region or event means

| Method | t31tfj | t32ulu |
|---|---|---|
| native | 0.121970 | 0.162294 |
| private | 0.117159 | 0.155236 |
| gate | 0.119342 | 0.157998 |
| rank1 | 0.120639 | 0.156755 |
| scalar | 0.124228 | 0.163287 |
| common | 0.124035 | 0.162613 |
| spatial | 0.125097 | 0.163444 |
| view | 0.124492 | 0.163189 |
| free | 0.122877 | 0.158885 |
| interpolate | 0.114140 | 0.143895 |
| zero | 0.120515 | 0.161847 |
| swap | 0.122975 | 0.161905 |
| fixed | 0.125615 | 0.164061 |

## Measured tradeoffs

Descriptive nondominated points among the fitted base methods only. Higher mIoU and lower actual bytes are favored. The right column also minimizes the mean of the relevant instruments’ r4 full batch medians. This is a common latency reference for every panel. Timing noise or negligible accuracy and header differences can change membership. This screen neither matches target byte budgets by retraining nor tests near-convergence.

| Panel | Eligible | Quality and total bytes | Quality, total bytes and r4 time |
|---|---|---|---|
| KNOWN | no | native, private, scalar, spatial | native, private, gate, scalar, spatial, free |
| GSD | no | native, gate, scalar, common, spatial | native, gate, scalar, common, spatial, free |
| SENSOR | no | native, scalar | native, scalar, common, view |
| BOTH | no | native, scalar, spatial, view | native, scalar, common, spatial, view |

## CPU measurements

A batch contains four images. Each sensor uses the first four evaluation sites at ratio 4. Head paths consume resident features and recompute any local mean. Full times include the unmodified shared encoder and preprocessing after loading crops and selected dates. MAC and local operation counts are per image. Sampling, pointwise pooling, and matrix MACs are listed separately in the source CSV. Nonlinearities, normalization, relative-position corrections and memory traffic are excluded from the MACs.

### s1

| Policy | Median ms | p95 ms | Images/s | Head ms | Head p95 ms | MAC/image | Local ops/image |
|---|---|---|---|---|---|---|---|
| encoder | 1923.126 | 2304.635 | 2.0799 |  |  |  |  |
| native | 1832.911 | 2508.679 | 2.1823 | 1.01430 | 2.24267 | 34685569536 | 0 |
| private | 2325.334 | 3427.617 | 1.7202 | 1.09991 | 2.36249 | 34685569536 | 0 |
| gate | 1421.129 | 2668.770 | 2.8147 | 7.80315 | 16.20848 | 34685569536 | 1771008 |
| rank1 | 1458.819 | 2239.126 | 2.7419 | 1.52992 | 3.00171 | 34686457152 | 0 |
| scalar | 2131.165 | 3873.177 | 1.8769 | 19.50505 | 32.62482 | 34685569536 | 10616833 |
| common | 2222.010 | 3686.554 | 1.8002 | 19.48950 | 34.74793 | 34685569536 | 10618368 |
| spatial | 1935.727 | 2983.419 | 2.0664 | 19.61722 | 29.26790 | 34685569536 | 10618368 |
| view | 2045.138 | 2284.989 | 1.9559 | 19.37251 | 31.57674 | 34685569536 | 10618368 |
| free | 1849.260 | 3017.957 | 2.1630 | 9.19004 | 15.56732 | 34689993216 | 8853120 |
| interpolate | 2093.871 | 2512.938 | 1.9103 | 2.08818 | 4.35553 | 34689993216 | 8640 |
| zero | 2051.275 | 2310.192 | 1.9500 | 19.64794 | 37.12060 | 34685569536 | 10618368 |
| swap | 2034.408 | 2349.677 | 1.9662 | 13.71320 | 19.36130 | 34685569536 | 10618368 |
| fixed | 2342.499 | 3355.576 | 1.7076 | 19.59997 | 34.08043 | 34685569536 | 10618368 |

### s2

| Policy | Median ms | p95 ms | Images/s | Head ms | Head p95 ms | MAC/image | Local ops/image |
|---|---|---|---|---|---|---|---|
| encoder | 1918.026 | 2670.122 | 2.0855 |  |  |  |  |
| native | 2023.375 | 2876.526 | 1.9769 | 0.68426 | 2.72982 | 34687117824 | 0 |
| private | 1824.333 | 2210.668 | 2.1926 | 0.63012 | 2.59714 | 34687117824 | 0 |
| gate | 2063.689 | 2149.730 | 1.9383 | 2.13743 | 6.70828 | 34687117824 | 1771008 |
| rank1 | 2058.136 | 2955.078 | 1.9435 | 1.03502 | 4.08222 | 34688005440 | 0 |
| scalar | 1823.839 | 3650.124 | 2.1932 | 5.44351 | 14.64552 | 34687117824 | 10616833 |
| common | 1957.274 | 2470.928 | 2.0437 | 5.65749 | 14.00129 | 34687117824 | 10618368 |
| spatial | 1889.815 | 2228.726 | 2.1166 | 5.65696 | 15.49288 | 34687117824 | 10618368 |
| view | 2082.586 | 2204.131 | 1.9207 | 6.00542 | 18.35656 | 34687117824 | 10618368 |
| free | 1956.747 | 2105.644 | 2.0442 | 4.71752 | 13.85545 | 34691541504 | 8853120 |
| interpolate | 2034.538 | 2400.822 | 1.9660 | 1.26489 | 3.39157 | 34691541504 | 8640 |
| zero | 2137.829 | 2351.589 | 1.8711 | 5.93828 | 14.65178 | 34687117824 | 10618368 |
| swap | 1968.330 | 2212.064 | 2.0322 | 5.51497 | 14.84020 | 34687117824 | 10618368 |
| fixed | 1907.578 | 2243.315 | 2.0969 | 5.73942 | 14.70636 | 34687117824 | 10618368 |

### spot

| Policy | Median ms | p95 ms | Images/s | Head ms | Head p95 ms | MAC/image | Local ops/image |
|---|---|---|---|---|---|---|---|
| encoder | 1517.633 | 1792.660 | 2.6357 |  |  |  |  |
| native | 1503.870 | 1829.222 | 2.6598 | 0.94631 | 2.12615 | 29408045568 | 0 |
| private | 1527.809 | 1731.730 | 2.6181 | 0.89007 | 1.35540 | 29408045568 | 0 |
| gate | 1579.577 | 2585.829 | 2.5323 | 3.16765 | 4.30649 | 29408045568 | 1771008 |
| rank1 | 1666.877 | 2129.335 | 2.3997 | 1.50134 | 2.03597 | 29408933184 | 0 |
| scalar | 1619.617 | 1761.692 | 2.4697 | 8.82427 | 11.17133 | 29408045568 | 10616833 |
| common | 1580.224 | 1736.470 | 2.5313 | 8.03291 | 11.14713 | 29408045568 | 10618368 |
| spatial | 1594.200 | 1663.892 | 2.5091 | 8.05304 | 10.82695 | 29408045568 | 10618368 |
| view | 1520.436 | 1666.396 | 2.6308 | 8.08832 | 10.50979 | 29408045568 | 10618368 |
| free | 1601.699 | 2344.336 | 2.4973 | 6.62730 | 8.40927 | 29412469248 | 8853120 |
| interpolate | 1549.621 | 2081.994 | 2.5813 | 1.78992 | 2.58453 | 29412469248 | 8640 |
| zero | 1584.809 | 1912.147 | 2.5240 | 7.98570 | 10.94995 | 29408045568 | 10618368 |
| swap | 1510.360 | 1605.311 | 2.6484 | 8.35942 | 10.22825 | 29408045568 | 10618368 |
| fixed | 1514.820 | 1845.090 | 2.6406 | 8.46475 | 10.64644 | 29408045568 | 10618368 |

## No-refit decomposition

[Design](DIAGNOSTICS.md) · [Detailed counts](DECOMPOSITION.csv) · [Numerical parity](ALGEBRA.csv)

Both channels are retained in the pointwise path in every column. Values indicate which half receives the spatial correction. Rates compare the corrected prediction with neither half active for the same trained model, pooled over valid pixels in paired cells and seeds.

| Panel | Method | Neither | 40 m | 10 m | Both | Flipped (%) | Net correct (%) | Net edge (%) | Net interior (%) |
|---|---|---|---|---|---|---|---|---|---|
| KNOWN | spatial | 0.209801 | 0.209842 | 0.233284 | 0.233246 | +28.82925 | +3.28235 | +3.16114 | +3.51556 |
| KNOWN | view | 0.221749 | 0.221738 | 0.226443 | 0.226431 | +9.76200 | +0.72209 | +0.78366 | +0.60364 |
| GSD | spatial | 0.187297 | 0.187289 | 0.200882 | 0.200934 | +25.65909 | +2.23072 | +2.17457 | +2.33875 |
| GSD | view | 0.190294 | 0.190303 | 0.196158 | 0.196103 | +18.91822 | +1.06908 | +0.83558 | +1.51831 |
| SENSOR | spatial | 0.138130 | 0.138051 | 0.144771 | 0.144678 | +31.43652 | +5.81451 | +5.36185 | +6.68537 |
| SENSOR | view | 0.143067 | 0.143087 | 0.145299 | 0.145225 | +12.07826 | +1.76839 | +1.64538 | +2.00504 |
| BOTH | spatial | 0.137762 | 0.137811 | 0.146830 | 0.146833 | +32.14649 | +5.94681 | +5.41120 | +6.97727 |
| BOTH | view | 0.144243 | 0.144356 | 0.146418 | 0.146482 | +24.81463 | +2.28306 | +1.81994 | +3.17406 |

# MA-1089 • Scale extrapolation

## H — Hypothesis
Modality-specific post-projector rotations learned from twofold coarsening beat native and ordinary corrections on both unseen coarsening levels in aggregate, with less storage than full maps.

## T — Facts
PA347. Protocol 0b49ca36, freeze 80a88e71. Reused MA-1081 geographic partition of PASTIS-HD. 72 training sites and 64 held sites, four dates per sensor. Original-resolution shared linear head fitted by ridge on 85% training sites for seeds 89, 189, 289. All maps fitted without target labels. Equal-weight means over three probes and four sensor-scale cells.

| Sensor and coarsening | Native | Shared rotation | Sensor View | Raw MSE / variance |
|---|---:|---:|---:|---:|
| Radar 3× | .19874 | .19919 | .19895 | .03748 |
| Radar 4× | .16848 | .17142 | .17204 | .04625 |
| Optical 3× | .11885 | .11988 | .11852 | .00886 |
| Optical 4× | .10198 | .10602 | .10612 | .01342 |

Fine native mIoU .23949 radar and .15093 optical. Mean degraded mIoU .14702 native, .14913 pooled rotation, .14891 View, .14797 fixed and .14689 swapped. Full serialized deployments cost 403843780 bytes native, 403892948 pooled and 403942092 View. View adds 48 blocks of 16×16 per instrument, 7077888 MACs per site for a single block application over 576 projected tokens. At 4× the matrix is squared once before application. CPU measurements include full encoder inference and the classifier.

## D — Interpretation
FAIL. The .00189 improvement over native misses the .003 partial gate. A single shared rotation is smaller and slightly better on average. The difference against that shared map changes sign under paired single-site deletion. No convincing benefit for modality-specific state. Both coarsening levels remain below fine native quality.

## C — Counter-hypothesis
Shared projector distribution shifts could account for most of the small gain. The sensor-specific intervention wins both 4× cells against the shared map but loses both 3× cells. Neither map can reconstruct the spatial detail removed by averaging.

## U — Unresolved
Same benchmark sites as MA-1081, AnySat pretraining exposure, synthetic block averaging and unchanged input grid. No independent sensor acquisition at 30 or 40 m. No claim about true optical transfer functions, more general resolutions or capacity.

## Verification note

The initial test assuming one wire digest per seed and method failed. A second frozen fit reproduced all 114 original payload hashes using one unchanged tensor body for each of the 27 seed-method combinations, varying only the four safetensors metadata keys' ordering. Byte lengths were identical within each combination. The revised check uses this reconstruction manifest. Neither predictions nor gate changed. View throughput ranged from 2.07 to 2.96 sites/s.

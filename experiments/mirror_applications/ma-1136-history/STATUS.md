# MA-1136

H (hypothesis) A learned one-dimensional context retains tracking against two-dimensional estimated dynamics.

T (facts) Seeds 113601–113603. 96 episodes each, 160 steps, payload and friction switch after 80. Six training combinations, three held combinations. No speed-limit failures. Aggregate means.

|Method|Return|Success|Recovery s|B|
|---|---:|---:|---:|---:|
|View|-.11309|.521|.871|1388|
|RMA analogue|-.10412|.514|.609|1440|
|Explicit ID|-.10438|.538|.483|1440|
|Constant|-.10213|.580|.212|152|
|Fixed rank one|-.09258|.705|.220|1372|
|FiLM|-.09857|.649|.234|1440|
|Residual|-.11472|.490|1.041|1524|
|Bank|-.15616|.510|1.578|1760|

D (interpretation) FAIL on cart. Saving 52 bytes costs .009 return against the two-coordinate model. Fixed rank one is smaller and stronger than View.

C (alternative) The diagonal holdout aligns mass and friction changes with the fixed sum axis. The learned line fits off-diagonal training variation. Constant feedback also beats the two-output predictor, limiting conclusions about latent dimensions.

U No falls, contacts, actual quadruped, native RMA training or hardware latency. No claim that scalar control fails generally. Future tests should vary holdout orientation and separate physical estimation error from policy response.

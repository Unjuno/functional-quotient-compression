# MA-1146

H (hypothesis) Four room rotations improve held-channel spectra over ordinary additive conditioning and retain room decay.

T (facts) Source e1b/e1c/e2a, held jr1. Seeds 114601–114603. Three channel-zero calibration directions per seed. Six disjoint channel-three queries. Raw input calibration budget 98310 B when used.

|Method|Total B|Room B|LSD dB|RT60 MAE s|CPU µs|
|---|---:|---:|---:|---:|---:|
|View|25620|16|5.888|.920|182|
|Add|25620|16|5.836|.918|190|
|Gain|25620|16|6.011|.916|166|
|Base|25604|0|6.366|.914|199|
|Local fit|25604|8960|6.034|.925|191|
|Mean spectrum|33032|16388|6.103|.923|127|
|Nearest|98566|98310|7.360|.015|2|
|Interpolation|98566|98310|7.698|.016|38|

D (interpretation) FAIL. Addition wins spectral error at equal bytes. Local waveform controls retain decay. Together with MA-1147 the results argue against further magnitude-only transfer with a shared phase. Next design should model temporal energy explicitly.

C (alternative) Post hoc using the first enrolled response phase instead of the shared phase raises per-room state to 16404 B. LSD stays 5.888 and RT60 error remains .860 s. Phase replacement alone is insufficient. Circular synthesis and short measurement windows complicate decay extrapolation.

U No physical microphone coordinates, native NAF or multiroom replication. Repeated splits are dependent.

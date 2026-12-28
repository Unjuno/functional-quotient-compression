# MA-1147

H (hypothesis) A sparse spectral code preserves the dense calibration quality with lower marginal storage.

T (facts) Three source fields. Office held out, seeds 114701–114703. Each split calibrates three of nine directions and predicts six. Offline normalized calibration costs 98310 bytes. Nearest and interpolation retain it. Shared retrieval bank costs 1867814 bytes. Header costs 256 bytes.

|Method|Total B|Room B|LSD dB|RT60 MAE s|Render µs|
|---|---:|---:|---:|---:|---:|
|View|1868459|389|6.505|.711|178|
|Dense|1884459|16389|5.870|.746|167|
|Gain|1868075|5|6.572|.742|183|
|Retrieve|1868071|1|6.973|.742|4|
|Nearest|98566|98310|6.946|.022|3|
|Interpolate|98566|98310|7.453|.022|40|
|Mean|1868070|0|7.832|.243|5|

D (interpretation) FAIL. Sparse loses .636 dB vs dense. Small marginal storage hides bank cost. Retaining local measurements preserves decay much better. No phase recovery demonstrated.

C (alternative) Every split selected ane. Its short padded response may explain the severe decay mismatch. Offline pruning to this one source reproduces outputs exactly at 623275 bytes, still larger than retaining the three office responses. This diagnostic cannot serve arbitrary new enrollments.

U One measured office, different array configurations, overlapping query sets, no joint receiver transfer or native retrieval NAF. Equalization uses circular filtering and can wrap late energy.

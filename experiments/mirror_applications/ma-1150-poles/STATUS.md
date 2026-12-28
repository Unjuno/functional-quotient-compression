# MA-1150 · FAIL

H (hypothesis) — Per-pole complex gains preserve low-band spectral quality with a smaller shared bank.

T (fact) — Freeze 5574c1aa. Calibration L207. E112, D105, L212 with splits 115001–03 each fit 10 and hold six receivers, disjoint from MA-1149 pairs. Three tests and 18 decoder comparisons.

D (fact) — Three-role totals and equal room means.

|Model|Bytes|LSD dB|Complex NMSE|µs/query|
|---|---:|---:|---:|---:|
|Direct|1590|11.47|10.26|8.49|
|Dense|11022|8.57|13.77|46.02|
|Pruned|4734|9.69|11.27|21.72|
|Gain|3743|30.74|1.02|20.68|
|Mirror|3791|26.12|1.06|26.62|
|Rank one|1734|12.83|1.51|22.38|

D (interpretation) — FAIL. Mirror saves 943 B over private pruning but misses its LSD by 16.43 dB. Rank one is smaller and better on LSD. Lower complex error near the zero-predictor NMSE of one provides little evidence of waveform recovery.

C (counter-hypothesis) — Phase cancellation during complex averaging or different recording delays could defeat the shared spectrum before adaptation.

U — Fixed order-zero images, 25–1600 Hz only. No native neural splitting, directional fit, or test of phase registration. Rooms previously used with different pairs. No general rejection of NAMS.

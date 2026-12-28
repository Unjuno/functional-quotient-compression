# MA-757 · FAIL

H (hypothesis) — Joint noise and state phase improves denoising of withheld control-level pairs.

T (fact) — Freeze 3e13c502. Seeds 75701–03. Same split as MA-756. Four noise levels and four controls, 12 training combinations, four withheld. Three tests and 168 reload comparisons.

D (fact) — Pixel MSE and CPU µs per output.

|Method|Bytes|Held|Seen pairs|Shifted held|µs|
|---|---:|---:|---:|---:|---:|
|Static gain|37664|.035587|.035577|.039914|.342|
|Linear gain|37664|.035426|.035503|.039678|.396|
|Cartesian|37792|.037381|.035584|.041664|.580|
|Time phase|37664|.035622|.035249|.039673|.543|
|State phase|37600|.035911|.035571|.040098|.484|
|Independent|49824|.034818|.033839|.038874|.313|
|Mirror|37664|.035927|.035587|.040092|.435|

Mirror control consistency error .029864 vs linear gain .029303. Pixel moment error .003902 vs .004201 respectively.

D (interpretation) — FAIL. Cartesian held parameters never receive gradients. Beating that baseline does not establish a benefit over gains.

C (counter-hypothesis) — State dependence may distort stable control information. Removing it improves held MSE in this screen.

U — Same data split across studies. No native diffusion schedule or FID evidence.

## Family redesign

Both MA-756 and MA-757 miss the simple gain comparison. Pause noisy-state phase. MA-758 should test simultaneous distinct controls and account for all input projections. Compare with direct linear fusion, shared execution and independent adapters. Keep the difference between physically fewer matrix products and a coefficient identity explicit.

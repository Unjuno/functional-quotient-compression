# MA-756 · FAIL

H (hypothesis) — Noisy-state rotation improves restoration over shared controls while retaining independent bank quality at lower cost.

T (fact) — Freeze 4c50d8cd. Seeds 75601–03, four control maps per image, additive noise .6. Three tests and 21 reload checks.

D (fact) — Means across seeds and conditions.

|Method|Bytes|Adapter B|Pixel MSE|Control MSE|µs|
|---|---:|---:|---:|---:|---:|
|None|33440|0|.044005|.040045|.054|
|Independent|49824|16384|.034960|.030536|.273|
|Gains|37664|4224|.036816|.032170|.280|
|Random scaling|38688|5248|.043035|.038945|.357|
|Sigmoid|37600|4160|.037014|.032245|.571|
|Shear|37600|4160|.036988|.032391|.433|
|Mirror|37600|4160|.036930|.032199|.403|

Mean worst-condition pixel excess over independent was .003067 for Mirror and .002913 for gains.

D (interpretation) — FAIL on shared-control comparison. The phase adapter saves 64 B over gains with slightly higher errors and runtime. Relative to independent, adapter storage falls 74.6% but total payload falls 24.5%.

C (counter-hypothesis) — Noisy coordinates may perturb useful control direction. Static gain already captures most of the measured benefit.

U — Three initializations and one split. No perceptual evaluation, native CtrLoRA or multi-step diffusion evidence.

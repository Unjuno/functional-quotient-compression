# MA-1134

H (hypothesis) A radial response plus private outliers fits axial variation more compactly than low rank while retaining restoration fidelity.

T (facts) BIL113, 11 even training planes and 10 odd test planes. Seeds 113401–113403. Synthetic restoration means.

|Model|Bytes|Relative L2|dB|CPU µs|
|---|---:|---:|---:|---:|
|Radial|2236|.3109|13.105|541|
|View|6460|.3041|13.250|369|
|Linear interpolation|174892|.3381|13.278|336|
|PCA 1|32052|.3623|13.050|356|
|PCA 4|79812|.3272|13.117|409|
|Mean|16132|.7788|12.352|351|
|Oracle|333652|0|13.533|390|

D (interpretation) NOT ESTABLISHED. The numerical screen cleared its quality and size gates. Each seed lost under .04 dB against full interpolation at 27.1 times smaller payload. No speed advantage over linear. Required native zoom and field tests remain absent.

C (alternative) Radial pooling may suppress measurement noise. In a post hoc diagnostic, random positions at equal size yielded 13.125 dB vs 13.250 for selected residuals. At 32 selected positions, 4348 bytes gave 13.236 dB and .3036 relative error. More residuals did not consistently improve response error. No selection change.

U One microscope stack with fixed illumination. No independent zoom, lens distortion, field variation, native Neural Lens Modeling or OmniLens++ comparison. No general optical compression claim.

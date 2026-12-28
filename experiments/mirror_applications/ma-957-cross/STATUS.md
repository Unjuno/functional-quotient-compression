# MA-957

H (hypothesis) Task angles with known C4 steering recover held action accuracy within two points of private filters and beat rank eight and gain by over a point.

T (fact) Seeds 95701–03. 32 tasks, 96 training patches and 256 held per task, Adam 400 updates. Means across three seeds.

|model|bytes|unrestricted|unit pairs|primary us/patch|
|---|---:|---:|---:|---:|
|shared|160|.54411|.55843|.02775|
|private steered|2144|1|1|.02519|
|private unsteered|2144|.49064|.49141|.02019|
|gain|1184|.75936|.76445|.02839|
|Mirror|1184|.85706|1|.03395|
|rank eight|1632|.83553|.84420|.02656|
|rank five|1056|.75830|.76839|.03340|

D (interpretation) FAIL. Primary gap 14.29 points despite beating both compressed controls. Rotations preserve each pair norm. Unrestricted task filters generally have different ratios of pair norms even after rescaling for sign. Fixing all pair norms removes this mismatch. Four actions add zero independent semantic tasks.

C (hypothesis) Optimization can contribute to the unrestricted gap. Ordinary polar coordinates explain perfect recovery on the matched family.

U (unknown) How many paid private radii are necessary and whether natural filters have this structure.

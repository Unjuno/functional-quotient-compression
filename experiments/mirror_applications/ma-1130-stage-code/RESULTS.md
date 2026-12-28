# MA-1130

H (hypothesis) A scalar per camera and one RGB vector per stage preserve neutral rendering and held edits while reducing stage bias storage.

T (facts) Seeds 113001–113003. Four cameras, 40 training and 18 held images. One excluded knob per device, both signs tested. Each model receives the same three knobs, 12 input bytes.

|Method|Neutral CIE76|Edited CIE76|Response MAE|Bytes|CPU µs|
|---|---:|---:|---:|---:|---:|
|Rank one|16.169|16.199|.02329|1352|417|
|Rank two|15.874|16.360|.02543|1404|426|
|Reuse vector|17.030|16.934|.02389|1348|312|
|Independent|15.852|16.411|.02731|1444|390|
|Shared|20.475|20.073|.02741|1300|377|

D (interpretation) FAIL. Rank one saves 92 B and improves response error across all seeds. Mean neutral deficit .316 exceeds .25. Rank two saves 40 B with a smaller neutral deficit but is a secondary comparator only.

C (alternative) Neutral differences against independent range from -.549 to +1.342. Fixed training budget and seed variability may explain the miss. This differs from the local exception failure in MA-1129.

U No native Modular ISP, Uni-ISP, GPU timing or independent new captures. Synthetic edits measure change fidelity only. Confirm rank two independently before promotion.

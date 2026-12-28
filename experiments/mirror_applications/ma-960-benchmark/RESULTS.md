# MA-960

H (hypothesis) Quantizing semantic coordinates on a shared rank-three basis retains at least 12 of 16 tasks on each structured family and beats rank two by at least four.

T (fact) Seeds 96001–03, 256 train and 1024 scale-shifted held inputs. Least squares and truncated SVD. Mean number below .15 relative RMS. Each cell pair is vision / edge.

|method|bytes|retained|us/input|
|---|---:|---:|---:|
|shared|160 / 228|0 / 0|.322 / .534|
|private|1120 / 1188|16 / 16|.590 / .893|
|private int8|416 / 484|16 / 16|.520 / .701|
|rank two|352 / 420|5 / 3.67|.586 / .807|
|rank three|480 / 548|14.67 / 15|.544 / .870|
|half codes|384 / 452|14.67 / 15|.621 / .795|
|Mirror|348 / 416|14.67 / 15|.621 / 1.016|

D (interpretation) PROMISING under the structured gate. All tested quarter turns had zero covariance discrepancy. Saving 68 bytes versus int8 private costs quality and time. On independent full-rank teachers all truncated banks retain zero while private int8 retains all 16.

C (hypothesis) The teacher favors rank three. Ordinary quantized SVD implements this view exactly. No evidence of additional independent capacity or unique Mirror benefit.

U (unknown) Natural spectra, full graph and vision architectures, learned group discovery and deployment timing.

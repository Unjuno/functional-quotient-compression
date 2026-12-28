# MA-959

H (hypothesis) C4 addresses alone recover independent filters with low error and nonzero aligned spread.

T (fact) Seeds 95901–03. Four tasks on 128 shared training and 1024 new Gaussian patches, one least squares solve. Independent means below.

|method|bytes|relative RMS|sign accuracy|aligned spread|us|
|---|---:|---:|---:|---:|---:|
|shared|196|.8612|.6714|0|.080|
|gauge|196|.8612|.6714|0|.239|
|orbit|196|.8837|.6548|0|.111|
|residual|708|0|1|.8837|.158|
|private|580|0|1|.8612|.128|

D (interpretation) FAIL. Orbit raw spread .8709 disappears after alignment. Invariant spread is numerically zero versus .3165 with private filters. Orbit reproduces the geometric control exactly. Counterfactual covariance errors below 1e-9 for all arms. Storing full deviations costs more than independent filters.

C (hypothesis) Selecting addresses from data might reduce approximation error, but a channel permutation preserves channel RMS for every input.

U (unknown) Minimum residual dimension and approximate symmetry in learned nonlinear networks.

# MA-660 · FAIL

H (hypothesis) — Unit-circle projection adapts faster than matched context updates and retains spectral LMS accuracy with half the writable state.

T (fact) — Freeze 2052de7f, seeds 66001–03. Each regime family has 48 streams of 128 predictions. Three tests, 81 reload checks.

D (fact) — Mean pre-update NMSE and aligned CPU time per step per stream.

|Mode|Bytes|Aligned|Gain|Mixed|µs|
|---|---:|---:|---:|---:|---:|
|Identity|7|.638|.625|.604|1.40|
|Diagonal|75|.897|.802|.849|3.84|
|Tangent|39|.219|.213|.825|15.46|
|Complex|71|.042|.044|1.043|13.79|
|Matrix|1163|.286|.157|.269|7.97|
|Last rank one|143|.558|.504|.524|3.93|
|Angular gradient|39|.062|.065|.745|14.60|
|Cross spectrum|39|.032|.037|.758|14.05|
|Mirror|39|.044|.048|.701|14.10|

First eight aligned steps after shifts gave .183 Mirror vs .129 cross spectrum.

D (interpretation) — FAIL. The direct phase estimator beats projection at the same storage. In the mixed basis even identity beats Mirror.

C (counter-hypothesis) — Direct observation is reliable enough here that averaging delays adaptation. Basis mismatch removes the diagonal spectral structure.

U — No native CAVIA meta-training, TTT language evaluation, long-horizon rollout or noise sweep. Timing includes Python overhead.

# MA-1111 | FAIL

## H · Hypothesis
A rank-four trajectory correction keeps maximum logit error at most .01, reduces bytes against full residual and beats full residual and replay on CPU p95.

## T · Facts
Seeds 111101–111103. Four agents, 128 tokens, 64 independent probes per seed. Worst error and mean seed timings, milliseconds. Random-target NLL is descriptive.

|Method|Cache B|Max error|Build|First|p95|
|---|---:|---:|---:|---:|---:|
|Native|525182|0|15.006|.438|.408|
|Hybrid|328818|1.78e-15|10.969|.206|.695|
|Full|230748|1.78e-15|6.685|.141|.643|
|Replay|66428|1.78e-15|.501|.947|2.488|
|Rank 0|99436|.63195|1.947|.160|.675|
|Rank 2|110158|.16913|8.215|.530|.935|
|Rank 4|120398|.12074|5.806|.193|.580|
|Rank 8|140878|.03967|6.514|.299|.898|
|Rank 16|181838|.01668|7.392|.158|.491|
|Rank 32|263758|3.33e-15|5.350|.198|.686|

## D · Interpretation
FAIL. Rank four misses the error gate despite near-identical random NLL (4.22993 versus native 4.23029). Even rank sixteen misses. Exact replay cuts cache bytes by 87.4% with roughly six times native p95. Full residual retains precision at lower bytes than rank 32.

## C · Counter-hypothesis
Rank-two weight changes propagate through nonlinear attention and can produce higher-rank hidden differences. Minimizing squared matrix error also need not minimize peak logit error.

## U · Limits
Short synthetic CPU prefixes. No long-context QA, device allocation or fused kernel evidence. Order and scheduling affect p95. No universal minimum rank claim.

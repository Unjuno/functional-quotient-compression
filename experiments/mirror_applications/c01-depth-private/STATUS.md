# C01 | Factorial depth test

H — Depth-specific input/output rotations and rank-one private updates together lower NLL by .005 vs both single arms and rank two, with negative factorial interaction and at most 80% of independent bytes.

T — Fresh seeds [1200011, 1200012, 1200013]. Tiny Shakespeare, same data and initialization schedule across methods. Means over seeds.

| method | NLL | bytes | batch ms | training s | Pareto |
|---|---:|---:|---:|---:|---|
| tie | 2.584501 | 24960 | 2.0270 | 1.315 | True |
| rotate | 2.560431 | 24976 | 2.4372 | 1.844 | True |
| rank1 | 2.565284 | 25216 | 2.1151 | 1.568 | True |
| both | 2.567508 | 25232 | 2.5959 | 2.035 | False |
| rank2 | 2.570382 | 25472 | 1.7633 | 1.411 | True |
| independent | 2.549218 | 33152 | 1.8621 | 1.335 | True |
| gain1 | 2.574140 | 25344 | 2.2241 | 1.548 | False |

Interaction 0.026293 nats. Per-seed values [0.054425, 0.025989, -0.001534]. Gate wins 0/3.

D — FAIL at fixed training budget. Frontier membership depends on measured CPU latency.

C — Gain modulation or higher rank can explain changes due to parameter count. Small differences can reflect training variability.

U — Sparse routing, convergence, external corpora and larger models.

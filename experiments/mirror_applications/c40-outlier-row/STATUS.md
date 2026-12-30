# C40 | Outlier allocation

H — Private outlier row beats paired pooling by .001 macro NLL, trails Q4 six by <=.0005 at identical bytes, improves >=4 books over paired and takes <=1.2x paired latency.

T — [1590011, 1590012, 1590013]. Uniform mean over six books. CPU ms. All arms use the same checkpoint per seed.

| mode | bytes | NLL | B1 | B32 | B32 P95 | Pareto |
|---|---:|---:|---:|---:|---:|---|
| none | 13076 | 2.3019013 | 0.301 | 1.456 | 1.934 | True |
| pooled3 | 13448 | 2.2959782 | 0.395 | 1.747 | 2.312 | True |
| hard6 | 13802 | 2.2948353 | 0.376 | 1.796 | 2.320 | True |
| soft6 | 13802 | 2.2947546 | 0.389 | 1.835 | 2.315 | True |
| q4six | 13448 | 2.2948437 | 0.391 | 1.835 | 2.239 | True |
| outlier | 13448 | 2.2966551 | 0.384 | 1.734 | 2.177 | False |
| central | 13448 | 2.2964691 | 0.394 | 1.715 | 2.206 | True |

D — FAIL. 0/3 gates.

NLL reduction from pooled3 to outlier in book order [-0.005568, -0.001806, -0.003072, 0.001568, -0.002448, 0.007263].

Forced singleton first, zero-based book indices [(1590011, 'outlier', '[(5,), (0,), (1, 2, 3, 4)]'), (1590011, 'central', '[(4,), (0, 5), (1, 2, 3)]'), (1590012, 'outlier', '[(5,), (0, 2), (1, 3, 4)]'), (1590012, 'central', '[(2,), (0, 5), (1, 3, 4)]'), (1590013, 'outlier', '[(5,), (0, 2), (1, 3, 4)]'), (1590013, 'central', '[(4,), (0, 1, 2, 3), (5,)]')].

C — Any singleton could help regardless of divergence. Pooling can lose signal even if the network has no extra independent functions.

U — Independent capacity and cross-corpus transfer.

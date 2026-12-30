# C41 | Sparse private row

H — Sparse outlier improves macro NLL over pooled3 by .001, trails Q4 six by <=.0005, harms no book by >.002 vs pooled3, costs <=36 extra bytes and <=1.2x B32 latency.

T — [1600011, 1600012, 1600013]. Uniform mean over six books. CPU ms. All arms use the same checkpoint per seed.

| mode | bytes | NLL | B1 | B32 | B32 P95 | Pareto |
|---|---:|---:|---:|---:|---:|---|
| none | 13076 | 2.3174816 | 0.306 | 1.498 | 2.165 | True |
| pooled3 | 13448 | 2.3115443 | 0.403 | 1.770 | 2.289 | True |
| hard6 | 13802 | 2.3103570 | 0.392 | 1.829 | 2.340 | True |
| soft6 | 13802 | 2.3096699 | 0.397 | 1.845 | 2.263 | True |
| q4six | 13448 | 2.3098017 | 0.407 | 1.834 | 2.194 | True |
| sparse | 13482 | 2.3115630 | 0.399 | 1.777 | 2.230 | False |
| central | 13482 | 2.3115523 | 0.402 | 1.778 | 2.319 | False |
| dense | 13566 | 2.3123919 | 0.396 | 1.786 | 2.425 | False |

D — FAIL. 0/3 gates.

NLL reduction from pooled3 to sparse in book order [-0.000979, 9e-06, -0.000526, 0.001465, -0.00037, 0.000289].

Book and parent indices [(1600011, 'sparse', '(5, 0)'), (1600011, 'central', '(4, 2)'), (1600012, 'sparse', '(5, 2)'), (1600012, 'central', '(4, 2)'), (1600013, 'sparse', '(5, 0)'), (1600013, 'central', '(2, 2)')].

C — Any singleton could help regardless of divergence. Pooling can lose signal even if the network has no extra independent functions.

U — Independent capacity and cross-corpus transfer.

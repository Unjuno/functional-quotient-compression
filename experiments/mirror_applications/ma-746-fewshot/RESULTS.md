# MA-746 · FAIL

H (hypothesis) — Angular adaptation beats vector controls and retains full-matrix quality for unseen relations.

T (fact) — Freeze dfcf491d. Three folds 74601–03, nine disjoint target relations each. 200 source steps and 80 adaptation steps. Three tests and 54 reload checks.

D (fact) — Mean filtered MRR by shots, bytes for the entire predictor, four-shot CPU µs.

|Method|Bytes|1|4|8|µs|
|---|---:|---:|---:|---:|---:|
|Full|15104|.3951|.4423|.4462|15.37|
|Vector|6464|.4072|.4631|.5006|10.03|
|Paired diagonal|6176|.4123|.4216|.4319|19.38|
|Tangent|6176|.2550|.2596|.2589|43.06|
|Complex|6464|.4071|.4241|.4501|56.89|
|Mirror|6176|.3812|.4244|.4044|47.76|

D (interpretation) — FAIL. A phase costs 32 B per relation versus 64 B for a vector, but four-shot MRR trails by .0387. At eight shots even the paired diagonal is more accurate.

C (counter-hypothesis) — DistMult pretraining favors diagonal adaptation. The phase-only identity initialization and unit magnitude constraint may hinder adaptation.

U — Reused graph, fixed updates, no pretrained GNN or unseen entity evidence. Next test targets private parameters by frequency rather than further phase-only adaptation.

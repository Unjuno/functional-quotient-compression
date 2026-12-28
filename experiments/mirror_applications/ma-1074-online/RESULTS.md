# MA-1074
H A diagonal item code improves online AUC at low optimizer cost.
T Three initialization seeds 107401–3 on five chronological MovieLens latest-small windows. Mean AUC frozen .595233, bias .597718, lookup .605423, full tuning .625237, diagonal and Mirror .595565. Mirror first beats frozen after one update in two seeds, never in third. Payload 25144 vs full 24892 B. Adam 2004 vs 48398 B. Mean update .101 vs .131 s.
D FAIL. Optimizer savings trade away quality. Ordinary diagonal matches.
C The dot product permits moving diagonal weights to the other side. Shared network tuning may capture changes a global scale cannot.
U Sparse optimizers, multiple timelines and actual deployment drift.

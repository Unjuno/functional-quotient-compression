# MA-1117 | Two-sided PairRE

Prepare PyKEEN Nations from MA-1123. Run on CPU with PyTorch.

```bash
ln -sfn ../ma-1123-kg-private/data data
sha256sum -c ../ma-1123-kg-private/sources.sha256
export PYTHONPATH=source:../ma-1116-domain-rotate/source:../ma-1123-kg-private/source OPENBLAS_NUM_THREADS=1
python source/sides.py development
python source/sides.py fresh
python -m unittest discover -s tests
```

Use the four MA-1116 geographic proxies. Uniformly choose one unordered pair of groups among observed pairs per eligible relation. Remove that pair in both directions for positives and negatives. Rank every head and tail with its own group against all entities. Filter all other known positives with average ties. See FREEZE.md for family definitions and evaluation splits.

PA386 PairRE uses normalized entities and two 16-dimensional scales per relation. Margin three with L1 distance. Basis models generate these scales via an eight-coordinate code and an 8 by 32 matrix. Scalar and gate learn separate head and tail scalar gains per region on native and basis weights respectively. Vector and View learn separate 16-dimensional gains. PA382 RotatE uses eight complex coordinates and margin six. Each fit uses 200 full Adam steps on 10780 candidate scores with masked balanced BCE. All payloads include the names and model header, entities, relation parameters and any required group lookup. Report CPU candidate scoring throughput before filtering.

Post-hoc `python source/subgroups.py` replays nine payloads and verifies hashes before disaggregating one-to-many scores. To check sensitivity to book exports, omit relation names containing exportbooks and weight the remaining per-relation MRR by query count within each split.

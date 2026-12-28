# MA-1119 | Ordered paths

Prepare the Nations data from MA-1123. Use CPU PyTorch.

```bash
ln -sfn ../ma-1123-kg-private/data data
sha256sum -c ../ma-1123-kg-private/sources.sha256
export PYTHONPATH=source:../ma-1123-kg-private/source OPENBLAS_NUM_THREADS=1
python source/paths.py development
python source/paths.py fresh
python -m unittest discover -s tests
```

Use only the official training edges to form the path graph. Remove relation name variants within a sequence, forbid repeated vertices and reject pairs with high inverse overlap. Each sampled relation set occurs once per seed. Shorter subsequences can be known. The sequence IDs under runs are zero-based lexicographic relation IDs. See FREEZE.md for sampling. A seed can reuse programs from another seed. Report per-seed mean reciprocal rank over positive sequence-head-tail triples, then average seeds. Candidate tails include all countries. Remove all other reachable answers to that sequence and head with average ties. RMSE covers all candidates including heads with no reachable tail.

PA385 motivates the ordered Hamilton product. Entity vectors are grouped into four quaternions. Normalize relation quaternions and score by the inner product of transformed head and tail. View adds one learned angle per nonterminal relation type reused across channels. Gain adds one scalar per type. PA382 supplies the commutative phase comparator. PA389 provides background on richer transformations.

Balanced BCE is averaged equally across lengths 1, 2 and 3 in every Adam step. One common fit per seed and architecture. Reverse and last-only reuse native weights. CPU warm score time includes composition and all 12544 scores per length. Ten repetitions exclude filtering. Serialized bytes include all names and weights plus method ID. No path-specific parameters or external path lookup.

Run `python source/audit_paths.py` after the fresh run to reproduce support, expected random MRR and the post-hoc frequency control. Expected random reciprocal rank among C remaining candidates is the harmonic sum through C divided by C. The frequency control uses only training graph incoming counts under the last relation and ignores the start node. It is a diagnostic of dataset bias without a deployment cost comparison.

# MA-1123 | Nations relation compression

Use CPU PyTorch. From this directory retrieve the PyKEEN Nations benchmark and verify against the pinned split digests before training.

```bash
mkdir -p data
for split in train valid test
do
  curl -fsSL "https://raw.githubusercontent.com/pykeen/pykeen/master/src/pykeen/datasets/nations/$split.txt" -o "data/$split.txt"
done
sha256sum -c sources.sha256
export OPENBLAS_NUM_THREADS=1 PYTHONPATH=source
python source/kg.py development
python source/kg.py fresh
python source/report.py
python -m unittest discover -s tests
```

Nations (Kinship and Nations benchmark distribution via PyKEEN) has 14 entities and 55 relations. Training uses 1592 positive triples and the remaining entries of the training tensor as negatives. Score all 10780 candidates per step. Official validation has 199 facts and test has 201. At evaluation remove every other known positive from the corresponding head or tail query. Average reciprocal rank over both directions. No test labels used for fitting. Relation IDs sorted lexically. Target relations excluded from dictionary discovery still have native training examples. Entity embeddings are jointly fit.

PA382, PA386 and PA390 inform the relation operator comparison. TuckER here is the basic bilinear core without batch normalization. Full operators have 256 coefficients. Extract source SVD directions from native parameters, project each relation and optionally restore its largest residual coordinates. The full index range fits in uint8. Payload includes names and all state. Relation bytes include TuckER core. Warm timing covers all scores before filtering. Update count is for each native fit shared across its compression sweep. No optimization after projection.

Fan buckets 0 through 3 encode observed multiple heads (bit 0) and multiple tails (bit 1) in training. Reciprocal panel requires at least one reversed edge under the same relation. Empty panels are blank. No domain or timestamp attributes available.

Run `python source/diagnostic.py` for post-hoc training MRR with train-only filtering and payload digest replay. No parameter changes. Inverse and composition-specific evaluation beyond same-relation reciprocals remains open.

# MA-1116 | Geographic cell transfer

Download Nations following MA-1123. Use CPU PyTorch.

```bash
ln -sfn ../ma-1123-kg-private/data data
sha256sum -c ../ma-1123-kg-private/sources.sha256
export PYTHONPATH=source:../ma-1123-kg-private/source OPENBLAS_NUM_THREADS=1
python source/domain.py development
python source/domain.py fresh
python -m unittest discover -s tests
```

Four explicit geographic groups as specified in PROTOCOL.json. The grouping is an experimental proxy, including USSR in the Europe/Eurasia group. It is not a benchmark-provided label. Seeded holdout selects one observed group per eligible relation, with no held-cell scores in training loss. This includes no negative examples from those cells. The split uses train-positive support to define eligible cells. The native baseline also sees the masked loss.

Rank all candidate heads and tails without restricting candidates to the test group. Determine region from the candidate head. Filter all other known positives, use average ties. Development and fresh splits differ. Only withheld official training facts are evaluated in fresh. No claim of independent corpus replication.

PA382 RotatE and PA383 ComplEx. A single region lookup feeds a head offset or phase addition. View and full can store corrections only at training-positive cells. Private coordinates are fixed by relation index. Their effect on unseen cells must pass through the fitted shared parameters. The serialized archive includes cell IDs, correction values and region lookup as applicable. Dense 55 by 14 by 14 scoring on CPU, excluding filtering. Training uses 200 full batch Adam steps at .03 with class balance over unmasked entries.

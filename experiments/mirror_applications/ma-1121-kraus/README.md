# MA-1121 | Real trace-preserving relation channels

Use the MA-1123 CPU PyTorch environment and download the pinned Nations data following that README. From here run

```bash
ln -sfn ../ma-1123-kg-private/data data
sha256sum -c ../ma-1123-kg-private/sources.sha256
export PYTHONPATH=source:../ma-1123-kg-private/source OPENBLAS_NUM_THREADS=1
python source/channel.py development
python source/channel.py fresh
python -m unittest discover -s tests
```

Use all 1592 training triples. Evaluate both head and tail ranks on 201 official test facts with all other known answers filtered and average ties. Same split as MA-1123. Score every triple at once in 200 Adam steps with class-balanced BCE. Width eight unit real entities. A pure input state maps to the sum of outer products of its operator outputs. Score ten times overlap with the tail state minus two. A trace-one state need not sum to one over nonorthogonal candidate entities.

PA390 inspires a restricted real model. Native stacks the per-relation operators vertically and orthonormalizes the columns. Shared operators are individually orthogonal and scaled by square roots of learned simplex weights. The implementation weights squared overlaps directly. Uniform uses no relation parameters. PA382 control uses MA-1123 RotatE. Completeness records maximum entrywise deviation from identity. All arrays stored float32 with mappings and header charged.

The shared scorer evaluates k operator projections once per head then mixes k scores per triple. Independent evaluates k projections per relation and head. CPU throughput is full 10780-candidate scoring before filtering averaged over 30 calls. Memory for temporary tensors excluded.

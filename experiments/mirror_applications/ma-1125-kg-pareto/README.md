# MA-1125 | Relation codes on real graphs

Use CPU PyTorch and NumPy. Run from this directory with an empty data directory.

```bash
for g in WN18RR FB15k-237
do
 mkdir -p "data/$g"
 curl -fsSL "https://raw.githubusercontent.com/TimDettmers/ConvE/master/$g.tar.gz" | tar xz -C "data/$g" train.txt valid.txt test.txt
done
mkdir -p data/ICEWS14
for s in train test
do
 curl -fsSL "https://raw.githubusercontent.com/INK-USC/RE-Net/master/data/ICEWS14/$s.txt" -o "data/ICEWS14/$s.txt"
done
sha256sum -c sources.sha256
export PYTHONPATH=source:../ma-1123-kg-private/source
python -m unittest discover -s tests
for mode in development fresh
do
 for g in WN18RR FB15k-237 ICEWS14
 do
  python source/bench.py "$mode" "$g"
 done
done
python source/report.py
```

Uniform corruptions can contain true facts. Training is transductive. A path means any two directed training edges independent of their types. This measures support, not compositional reasoning. The two strata get up to 64 examples each. Scores use exhaustive train entity tails. Per-query warm p95 excludes filtering and rank computation. Times depend on host contention. Payload uses torch.save including dictionary strings and format overhead. Kraus uses two diagonal real operators with coordinate-wise unit norm over channels. TuckER has a four-dimensional core relation axis. Temporal ComplEx adds the same learned weekly sinusoidal vector across relations.

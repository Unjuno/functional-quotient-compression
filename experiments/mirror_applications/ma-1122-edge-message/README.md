# MA-1122 | Held induced subgraphs

Prepare the Nations benchmark from MA-1123, then use CPU PyTorch.

```bash
ln -sfn ../ma-1123-kg-private/data data
sha256sum -c ../ma-1123-kg-private/sources.sha256
export PYTHONPATH=source:../ma-1123-kg-private/source OPENBLAS_NUM_THREADS=1
python source/edge.py development
python source/edge.py fresh
python -m unittest discover -s tests
```

Remove the full six-entity square from every relation. The other facts supply directed messages and masked balanced BCE. All entities remain candidates. Score both directions with average ties after removing other true answers. One layer, no sampling. Full assigns an independent matrix to each edge type. Basis uses four learned matrices with relation weights. The PA387 product analogue reuses decoder relation vectors. View rotates adjacent feature pairs before a shared matrix, with two pairs per angle. Gain scales the same groups. PA382 motivates rotational parameterization.

Header, mappings, embeddings, graph and model weights are serialized. Each active edge uses 256 matrix MACs. Basis mixing adds 55 times 4 times 256 per graph. Extra scalar operations exclude trigonometry, degree normalization and accumulation. All models add 14 times 256 self MACs and 10780 times 16 decoder MACs. CPU timing includes edge propagation, full scoring and converting stored indices, excluding filtering. Only full-graph execution was measured. Static inference could also cache final node embeddings.

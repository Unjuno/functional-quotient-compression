# MA-1086 • AlphaEarth pooled map readout

Use Python 3.12, torch 2.6 CPU, numpy 2.2.6, safetensors 0.8, requests and pytest. Set EO to an external cache and PYTHONPATH=source. Save https://data.overheid.nl/sites/default/files/dataset/f37c3649-cc52-4e48-a864-870ae42807a2/resources/lbom.zip as $EO/lbom.zip (SHA256 d5ea9d25ff5413a79910976201f248fa3925fcef248d3292403c1012f3d0fa02). Scores from Dutch Leefbaarometer 3.0, 2020, grid CSV. Tile source Khot, Zhou and Wang, Applying foundation model embeddings towards urban livability evaluation, 2026, CC BY 4.0. Google Satellite Embedding annual 2020 via akhot2/alphaearth-livability-2020 at 37f31db62b3d35a569705fcce8a871ec56617ed7. HTTP ranges pinned by offset and digest in runs. Only full members inside each range used.

```bash
mkdir -p runs
for s in dev fresh; do
 python -B source/tiles.py "$s"
 python -B source/index.py "$s"
 python -B source/run.py "$s"
done
python -B source/score.py
python -B source/audit.py
python -B -m pytest -q tests
```

Scores use the grid ID in the file name as join key. Full window means are the deployed index, distinct from raw dense source imagery. Region is a deterministic grid lookup. Adjacent pairs rotate by task angle plus region angle, with one shared 64-vector. Gate scales those same pairs. Single drops region terms. Flipped changes only the inference region. Rank three uses a 64 by 3 projection and four independent three-component vectors. CPU timings include 100 repeated in-memory deserializations and 100 head calls separately, elapsed averages per batch. No paid API, GPU, optimizer state at inference or test threshold search.

# MA-1100 | Synthetic serving diagnostic

Use Python and NumPy in this folder.

```bash
export PYTHONPATH=source OPENBLAS_NUM_THREADS=1
python source/bank.py development
python source/bank.py fresh
python -m unittest discover -s tests
```

See PROTOCOL.json and FREEZE.md. The CPU cluster control is a joint SVD analogue of PA351 with true family IDs supplied and serialized. No optimization updates. Each seed uses the same bank for the two traffic patterns. MACs include the common projection, with separate scalar multiply counts. Cold load, build and timed forward are separate. Timing samples are stored in seconds. Exact payload hash replay requires the same NumPy and linear algebra environment.

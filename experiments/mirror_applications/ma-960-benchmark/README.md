# MA-960 | Non-orbit utility benchmark

PA275 quarter-turn responses and PA277 two-node radial messages with the PA278 scalar-vector product. All tasks share exact geometry. PA279 and PA280 motivate comparing semantic variation separately from learned symmetry. No soft assignment or discovery stage is needed for these known transformations.

From a scratch copy with NumPy, OPENBLAS_NUM_THREADS=1 and PYTHONPATH=source:
`python -m unittest discover -s tests`, `python source/bench.py development`, `python source/bench.py fresh`.
See FREEZE.md for the pre-evaluation radial correction. The header encodes method, shapes and dtypes. Scale factors are per column, filters and bases are float32. Rank three with int8 task coefficients is called Mirror. CPU microseconds per input include features, dequantization and application of all 16 tasks. MACs count the head only. Vision permutes four patches and edge computes a norm, 16 exponentials and 48 component products per input.

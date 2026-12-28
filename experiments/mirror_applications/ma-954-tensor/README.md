# MA-954 | Irrep multiplicities (PA278)

From this directory with PyTorch 2.6, numpy and e3nn 0.6.0 run
`PYTHONPATH=source python -m unittest discover -s tests` then
`python source/tensor.py development` and `python source/tensor.py fresh`
in a scratch checkout. See FREEZE.md for reload tolerance.
RESULTS_CORE.csv reports per-edge CPU microseconds including coefficient construction, harmonics and coupling. Five paths, 80 coefficients per edge. Bytes include serialized parameters and layout. Standard library buffers regenerate.

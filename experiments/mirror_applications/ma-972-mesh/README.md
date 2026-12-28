# MA-972 | PA295 numerical MZI configuration study

Run with NumPy and PYTHONPATH=source in a scratch checkout using
`python -m unittest discover -s tests`, `python source/mesh.py development`, `python source/mesh.py fresh`.

Eight alternating layers, 28 ideal two-port cells. Each applies input phase on port one then a real half-angle rotation with a common half-angle complex phase. Eight final phases complete the mesh. The stress case adds static independent .01 rad standard deviation per setting and .1 dB loss per traversed cell. This is a sensitivity test without calibration. CPU microseconds include decoding and synthesizing a matrix in a batch of 32. Changed bits count whole changed words without bus overhead, not bit flips. Stored bytes include 96-byte header and support indices. See FREEZE.md for development correction.

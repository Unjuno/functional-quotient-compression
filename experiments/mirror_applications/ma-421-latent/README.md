# MA-421
Run OPENBLAS_NUM_THREADS=1 python source/bench.py fresh and PYTHONPATH=source python -m unittest discover -s tests with NumPy. Decoder rebuilds the Fourier grid on every call. MAC counts cover synthesis products only. Local2/8 indicate coefficients per tile, global counts per signal. Swap is a code permutation without refitting. Global modes have no tile address. See STATUS.md.

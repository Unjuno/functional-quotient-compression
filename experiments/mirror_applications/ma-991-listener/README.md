# MA-991 | PA292 measured retrieval screen

Requires NumPy, netCDF4, curl, writable /dev/shm/son. In a scratch checkout set OPENBLAS_NUM_THREADS=1 and PYTHONPATH=source. Run `python -m unittest discover -s tests`, `python source/listener.py development`, then `python source/listener.py fresh`. The public SONICOM WebDAV path is in fetch.py. Verify SHA256s against runs/*.json. Prior hashes from the reconciled MA-990 study are in source/ma990.csv. No raw files redistributed.

Use 30 measured log magnitude maps. Select listeners by five-direction squared error. Dense and sparse methods correct the nearest map by direction-independent mean offsets. Kernel ridge fits spatially varying offsets. Four averages spectra in dB. LSD averages frequency RMS over held directions and ears. ILD error is RMS of the left-right dB error difference. Times cover reconstruction of all 793 directions, excluding fitting. Nearest returns a view. No waveform synthesis.

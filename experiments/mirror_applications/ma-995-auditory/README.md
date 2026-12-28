# MA-995 | PA292 and PA293 measured spectral frontier

SONICOM HRTF Dataset, Imperial College public WebDAV, FreeFieldCompMinPhase 48 kHz. SOFA metadata states Creative Commons Attribution-ShareAlike 3.0 Unported. No raw subject files redistributed. Derived measurements and hashes in runs. The MA-990 manifest is from 6573b2bd3d5d69868ea403ae06412a4872322abb.

In a scratch copy with NumPy, netCDF4, curl, OPENBLAS_NUM_THREADS=1 and PYTHONPATH=source run `python -m unittest discover -s tests`, `python source/benchmark.py development`, `python source/benchmark.py fresh`.

MA-993 supplies the fixed 32-anchor design. Compare nearest grid, four-prototype retrieval, population mean and Gaussian residual interpolation at full spectral width or PCA rank 16 and 32. Suffix 8 denotes int8 and a paid float32 scale. Mirror denotes rank 16 and rank328 denotes rank 32 int8. Each reconstruction uses 793 directions and 210 ear-frequency entries per direction. Rank r incurs 793 r (32 + 210) MACs for the two main products. Direction matching compares each held measured spectrum with all held predictions. Identical candidates tie at the first index, which can penalize grid lookup. This is a spectral proxy. Timings include reconstruction from resident shared state. The mean is returned as a view.

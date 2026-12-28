# MA-1134 | Axial calibration

Use NumPy, tifffile and the [pyOTF fixtures](https://github.com/david-hoffman/pyOTF/tree/d641ff6cde1fac6e77ff2d47629d981831a75912/fixtures). No input data redistributed.

```bash
mkdir -p data
for f in BIL113_zstack_z300nm_current.tif BIL113_zstack_z300nm_current_Settings.txt psf_wl520nm_z300nm_x130nm_na0.85_n1.0.tif
do
 curl -fsSL "https://raw.githubusercontent.com/david-hoffman/pyOTF/d641ff6cde1fac6e77ff2d47629d981831a75912/fixtures/$f" -o "data/$f"
done
sha256sum -c sources.sha256
export PYTHONPATH=source OPENBLAS_NUM_THREADS=1
python source/focus.py development
python -m unittest discover -s tests
python source/focus.py fresh
python source/diagnose.py
```

The BIL113 settings record 560 nm excitation, 40 ms exposures and sample piezo spacing 0.3 µm. The learned state represents even planes. Reconstruct odd planes by interpolation. Store per-radius averages and 64 largest absolute deviations with uint16 positions. Fixed header 256 bytes. CPU time includes three transforms per reconstruction after decoding. Scene seeds vary rectangles and noise only.

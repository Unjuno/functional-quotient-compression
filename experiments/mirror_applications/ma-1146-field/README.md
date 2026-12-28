# MA-1146 | Angular room field

Use CPU PyTorch, NumPy, scipy and curl. [OpenSLR 28](https://www.openslr.org/28/) RWCP measurements, Apache 2.0 per release. Data excluded. MA-1147 utility functions supply CRC-verified extraction and metrics.

```bash
mkdir -p data
export PYTHONPATH=source OPENBLAS_NUM_THREADS=1
python source/fetch.py e1b e1c e2a ofc
python source/angular.py development
python -m unittest discover -s tests
python source/fetch.py jr1
sha256sum -c sources.sha256
python source/angular.py fresh
```

Use 8192 samples at 16 kHz, unit energy. Input is angular sine, cosine and channel number divided by three. Train on channels 0 through 2. Calibrate target channel 0 at three directions. Test channel 3 at the remaining six. The field outputs 128 band means in dB, each repeated 32 times with last value extended to Nyquist. A paid e2a phase template supplies inverse FFT phase. The mean baseline uses all 4097 spectral bins. Source training codes are discarded. Storage includes a 256-byte header. Timing excludes payload loading. See MA-1147 for the peak-relative clarity and decay metrics. RT60 is a finite-window extrapolation.
Run python source/phase_check.py for the post hoc phase replacement diagnostic.

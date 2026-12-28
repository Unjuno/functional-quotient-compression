# MA-757 · Noise and control pairing

PA190 and PA191 mechanism. Reuse MA-756 conditions, serializer and digits. Train the base on four alternating noise levels. During adapter training, omit the matching control at each level. Compare diagonal held cells on new images. Shift stress adds .1 to noise while retaining the discrete Cartesian index. The base receives only noisy pixels. Mirror multiplies a learned intercept plus slope times noise by the first four hidden channels to rotate paired control projections.

    export PYTHONPATH=source OPENBLAS_NUM_THREADS=1
    python -m unittest discover -s tests
    python source/noise.py development
    python source/noise.py fresh

Time ten batches after reload, computing all four controls together. Count dense matrix products. Moment error uses squared differences of means and standard deviations per pixel. It is descriptive and does not measure perceptual quality.

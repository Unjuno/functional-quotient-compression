# MA-1154 · Paid private echoes

PA407, PA409 and PA411 motivate this observed-waveform screen. Follow MA-1149 BUT Speech@FIT ReverbDB 19_06 extraction (Building and Evaluation of a Real Room Impulse Response Dataset). Link data to the extracted rooms. Hotel coordinates are flagged by the provider and unused.

    export PYTHONPATH=source OPENBLAS_NUM_THREADS=1
    python -m unittest discover -s tests
    python source/echo.py development
    python source/echo.py fresh

Align four unit-energy context waveforms to median peak, average, then predict each encoded recording by shifting and scaling this template. Pay the absolute peak index and gain plus signed sparse errors. Retrieval instead retains all four contexts and pays a selection byte. The late variant only corrects samples beyond 50 ms after the peak. All state including template bytes is serialized. Standalone spends the template allowance on 534 extra taps per recording. Raw is a zero-copy float32 view. Ten decode repetitions per batch. RT60 extrapolates the -5 to -25 dB energy interval by three, subject to one-second recording truncation.

# MA-681 · Prefix reuse and periodic stream schedule

PA153 and PA10. Unlike the static coefficients in MA-679/680, this screen forks recurrent state at the supplied common-prefix boundary. Every stream first shares a bias clock. Thereafter stream-specific offsets index eight phase vectors. Mirror materializes an eight by 32 by 64 bias schedule once per timed invocation. Native cached offsets gather on every suffix step. Table baselines store expanded biases and a shared prefix bias bank.

    export PYTHONPATH=source OPENBLAS_NUM_THREADS=1
    python -m unittest discover -s tests
    python source/schedule.py development
    python source/schedule.py fresh

CPU medians over seven rotating-order batches, then average throughput over worlds. Every output is materialized. Perturb stream 31 from step 240 and compare all prior outputs and other streams. MACs count recurrent matrix products. Report persistent weights, state and extra schedule separately. State excludes common inputs, outputs and temporary arithmetic.

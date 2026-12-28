# MA-633 · Discrete layer registration

PA136 mechanism test. The ROME diagnostic of 2026-11-03 requires a distinction from ordinary joint update factorization. Circularly align each layer to the first by exhaustive discrete search on twelve off-diagonal edit keys. Different shifts can produce a bank of rank greater than six from six canonical modes. All diagonal coefficients are encoded using their target values.

    export PYTHONPATH=source OPENBLAS_NUM_THREADS=1
    python -m unittest discover -s tests
    python source/shift.py development
    python source/shift.py fresh

parent.py extracts MA-632's world generator through target construction. All controls use its compressed NPZ format including edit IDs, schema and four float32 base matrices. The first base is the parent matrix. Edit-only size excludes bases. Each of 16 one-hot keys selects its own column. Locality is off-key response norm relative to target, structurally zero. Timings cover 50 materializations after loading. Direct returns an existing array. Matrix MACs exclude indexing, copies and registration search. No gradient updates.

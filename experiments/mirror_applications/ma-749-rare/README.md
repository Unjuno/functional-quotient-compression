# MA-749 · Scoped private graph scores

PA188 and PA18 mechanism screen. Use the MA-1123 PyKEEN Nations retrieval and kg.py. Entity vectors and four learned basis matrices define a bilinear scorer. Rare relations have at most twelve training links. Add a rank-two correction only where the shared score is positive. Compare with a continuous sigmoid gate, unconditional correction, random allocation, diagonal, full residuals and fully independent scoring matrices.

    sha256sum -c sources.sha256
    export PYTHONPATH=source OPENBLAS_NUM_THREADS=1
    python -m unittest discover -s tests
    python source/rare.py development
    python source/rare.py fresh

Joint weighted BCE. Private bytes include uint8 indices. Header includes entity and relation dictionaries. Timings average 100 full score tensors after reload. MAC proxy covers dense matrix products. Label substrings are descriptive and may mix meanings such as violent and nonviolent.

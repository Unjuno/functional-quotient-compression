# MA-334 | Hidden permutation storage

PA37 and PA47 motivate a restricted permutation orbit. Store each hidden unit as one row containing incoming and outgoing weights. Lexicographic sorting of raw row bytes defines a canonical representative. Compare first-copy referencing, factorial coding of permutations, zlib and raw banks. The first-copy control omits the initial address. Duplicate or unmatched rows trigger whole-copy fallback. No extra functions are created.

Run python source/bench.py development then fresh with NumPy and OPENBLAS_NUM_THREADS=1. All payloads include a 128-byte header. Timing covers all eight layouts. Error compares to the first layout and is expected to increase for perturbed weights. Exact tests compare decoded bytes against each original. Stable compares the first stored block after reversing bank order and is a canonicality diagnostic only for sorted storage.

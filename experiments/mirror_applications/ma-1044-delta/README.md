# MA-1044

Use official PGM-index and header hashes in ../ma-1042-pgm-domain-residual-view/source/PGM_SOURCE.md. Compile with g++ -O3 -std=c++17 -I/dev/shm/pgm/include source/window.cpp -o /tmp/window44. Keep assertions enabled. Run /tmp/window44 SEED /tmp/payload for each seed and concatenate stdout with RESULTS_CORE.csv header. Run python -m unittest discover -s tests.

Modes 0 dynamic, 1 full rebuild, 2 explicit (all exceptions), 3 first shift, 4 mean. Each stream uses native uint64 header, keys, shift/count per window then index and displacement pairs. Decode checks exact keys every version. Reconstruct search index deterministically. Query timing uses live indexes. Base bucket is known from integer division because generator prevents cross-bucket displacement. No arbitrary insert support claimed. Update excludes serialization, initial build and validation. 512 replacements per window, no training. Concurrent vision load makes timings descriptive only.

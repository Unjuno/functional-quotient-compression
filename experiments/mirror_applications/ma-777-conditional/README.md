# MA-777 · Conditional latent translations

PA201 and PA101 mechanism. Follow MA-776 to obtain the pinned Pythia files and dependencies. Its chart implementation and payload format are shared. The train extraction omits each matching directive and comparison template. Use 32 examples for each of twelve observed combinations. Fit additive least squares before training shared or per-behavior chart refinements. The raw control skips centering. At inference each requested template is paired with the corresponding held directive. The nearest neutral training centroid determines whether to apply that request.

    export PYTHONPATH=source OPENBLAS_NUM_THREADS=1
    python -m unittest discover -s tests
    python source/conditional.py development extract
    python source/conditional.py fresh extract
    python source/check.py

All modes pay common centroid, behavior and condition slots, including unused values. The frozen LM adds 168144129 bytes. CPU timings cover four simultaneous requests including gating, reported per direction per prompt. MAC counts include centroid comparisons and coupling projections. Transfer error is relative to target displacement. Off-target measures average absolute displacement norm on mismatched templates. Success means a positive desired-token logit change.

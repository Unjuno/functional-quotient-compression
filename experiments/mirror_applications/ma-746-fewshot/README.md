# MA-746 · New relations from examples

PA188, PA189 and PA129 mechanism screen. Use the MA-1123 Nations extraction and kg.py. DistMult learns the source entity table without the nine current target relations. The encoder stays frozen. Only relation codes adapt. Each relation with at least 12 edges is eligible. Support and query use separate edges within the original train file. This is a new relation partition of an existing graph.

    sha256sum -c sources.sha256
    export PYTHONPATH=source OPENBLAS_NUM_THREADS=1
    python -m unittest discover -s tests
    python source/adapt.py development
    python source/adapt.py fresh

Filtered ranks pool heads and tails within each fold. Complete bytes include a fixed 2048-byte header, dictionaries, held IDs, frozen entity and source relation vectors and nine new codes. Incremental bytes assume the same header capacity. Times cover scoring all new relations after decode, 100 calls. MACs count matrix products only.

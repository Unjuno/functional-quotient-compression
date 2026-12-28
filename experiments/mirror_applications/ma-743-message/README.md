# MA-743 · One-sided graph message reflection

PA189 and PA188. MA-741 and MA-742 matched ordinary factor generators. This insertion is nonlinear in the source entity. Multiply entity and relation, group channels in pairs, and reflect only messages whose projection onto the relation direction is negative. Aggregate incoming messages by mean and apply one shared matrix plus self residual before tanh. Score with DistMult. Matched alternatives use linear reflection, gain or shifted rectification. R-GCN uses four bases.

Use MA-1123 instructions to obtain PyKEEN Nations in data. The sibling kg.py supplies split encoding, serialization and filtered ranking.

    sha256sum -c sources.sha256
    export OPENBLAS_NUM_THREADS=1 PYTHONPATH=source
    python -m unittest discover -s tests
    python source/message.py development
    python source/message.py fresh

Complete payload includes the 2048-byte metadata header and dense uint8 train adjacency when needed. Model uses transductive training links only for aggregation. Filter known positives at evaluation and average head and tail ranks with midpoint ties. Matrix MACs exclude elementwise operations. CPU timings average 100 full graph evaluations after reload.

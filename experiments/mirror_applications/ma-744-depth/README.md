# MA-744 · Held relation-depth edges

PA188 and PA189. See MA-1123 for pinned PyKEEN Nations acquisition and kg.py. The pre-development amendment makes each phase depend on the current two-channel norm. Compare to an explicit sine/cosine factorization and unconstrained relation by depth phase table. The Cartesian masked entries retain initialization. R-GCN baseline includes a shared output matrix per layer after basis transforms.

    sha256sum -c sources.sha256
    export PYTHONPATH=source OPENBLAS_NUM_THREADS=1
    python -m unittest discover -s tests
    python source/depth.py development
    python source/depth.py fresh

Each layer drops relations whose index modulo three equals the layer index during propagation. Restore all training edges at test or keep the mask for a diagnostic. Loss includes all training links. No test edge enters propagation. Header, adjacency and parameters serialized. Matrix MACs omit nonlinear and elementwise work. Time 100 full-graph calls after reload.

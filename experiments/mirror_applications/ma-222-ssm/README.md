# State sharing and readout coordinates
Run PYTHONPATH=source python -m unittest discover -s tests then python source/scan.py development and python source/scan.py fresh with one BLAS thread and NumPy.

S4D (2206.11893) motivates diagonal recurrence. Mamba (2312.00752) motivates the selective variant with input-dependent readout and step. This tests a component only. PA11 motivates keyed state transforms. The first role sets the reference frame. Pairwise Procrustes fits each supplied projection. Applying inverse rotations to the state is equivalent to rotating projection rows before inference. Rank and fold cache expanded readouts. Model bytes exclude these deterministic caches, reported separately. Full repeats the recurrence even when sharing is possible.

Effective bandwidth counts one state read and write per step divided by time, not measured DRAM traffic. Dense MACs count projections and selective dot products. Timing includes elementwise work and output stacking, excludes loading and weight fitting. Final state bytes are raw fp32 with shape defined by the model and batch. No training updates.

# MA-396 | Class transfer

PA61 motivates factorized token embeddings and PA60 motivates grouping tokens. Every ID has a paid frozen four-dimensional feature vector. Classes are ID modulo eight. Each class has 24 fit tokens and eight held tokens. The wrong grouping uses floor(ID/8) modulo eight. Only IDs below 192 supply training targets. Compare shared projection, class gains, class-specific projections, individual rotations and shared class rotations.

Run python source/bench.py development then fresh on CPU PyTorch. The population objective is soft-label NLL. Timing includes role transformation and indexing. MACs count the projection. The serialized bank charges all codes, including held rows. The private model has no supervision for its held angles.

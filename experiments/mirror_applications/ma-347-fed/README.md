# MA-347 | Signed superposition

PA40 motivates per-client codes and PA11 motivates sign binding. Three independent sign masks bind each set of eight contiguous public synthetic client IDs. Average the three unbound estimates and snap to the nearest supplied prototype. The index control stores the same prototype table with explicit assignments. Recovery measures nearest-prototype agreement, not identity verification. No privacy protection is implied.

Run python source/bench.py development and then fresh using single-threaded NumPy. All timings include parsing, key regeneration where applicable, retrieval and readout. MACs count matrix products. Sign multiplications are reported separately. All payloads include the shared FP32 readout and header. The sign generator uses NumPy default_rng with the paid seed. No optimization updates.

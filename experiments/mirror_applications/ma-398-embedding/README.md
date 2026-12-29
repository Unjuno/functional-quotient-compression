# MA-398 | Compacting a learned code bank

PA58 and PA60 motivate sharing embedding rows. Train 256 codes for 150 steps. For functional grouping, center logits over classes on 32 validation contexts, flatten each token's responses and cluster those signatures. Compare direct clustering of the learned codes, static hash or random assignment and private rows. Restart Adam in every arm and recover for 50 steps. No audit contexts influence grouping.

Run python source/bench.py development then fresh with CPU PyTorch. The compact bank stores only 16 rows, 256 one-byte IDs, projection and header. Known hash and identity mappings use no table. Fit times include clustering when applicable. Timed inference includes indexing and projection. MACs omit pointwise context gains. Audit contexts use a separate deterministic stream.

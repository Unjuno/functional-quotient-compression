# MA-619

Use CPU PyTorch and NumPy. Run PYTHONPATH=source python -m unittest discover -s tests then python source/bench.py development and fresh in a scratch copy.

No optimizer updates. Each supplied function code scales eight channels between two shared matrices before tanh. Keys are concatenated unit vectors. Stress replaces structured keys by independent ones. Estimate product subkeys from the labeled bank by averaging each half along the complementary index and normalizing. Dense uses original keys. Flat materializes concatenated estimated subkeys. Random permutes dense keys. Oracle receives labels. Half stores dense keys in FP16 then expands at load.

Per program, four independent noisy queries and Gaussian data vectors must all recover the correct address and output within 1e-5 max absolute error for verified count. No independent capacity claim. Timing separates routing from joint evaluation on 4096 queries. MAC counts per query exclude argmax, elementwise modulation and tanh. All methods pay for the full value bank.

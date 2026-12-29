# MA-339 | Alignment and task composition

PA37 motivates Hungarian assignment on each hidden unit's concatenated incoming and outgoing weights. PA27 motivates trimming to 154 of 768 coordinates followed by majority sign by magnitude and disjoint mean. The reference is only used to merge. All deployed models store the resulting weights or bases, shapes and task coefficients. No original permutations are needed for prediction. Task ID is supplied. Single-model controls repeat one prediction rule while private low-rank residuals and shared PCA select task weights.

Run python source/bench.py development then fresh with single-threaded NumPy and SciPy. Timing includes parsing and reconstructing all eight tasks on 512 shared inputs. MACs exclude ReLU and additions. Synthetic function reconstruction measures interference with each original task. No fitting to evaluation outputs occurs.

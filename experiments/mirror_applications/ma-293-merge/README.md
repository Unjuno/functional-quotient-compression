# Signed task pairs
PA26 motivates adding and subtracting single-task deltas. Infer the nearest pair rotation from each relative matrix using its block trace and skew. All 30 pair queries are held out from code extraction. Polar normalizes the dense merged matrix by SVD. Product uses transpose for the negative direction. Both regimes add observation noise to singletons. Time includes composition. MACs cover dense application only.

Run OPENBLAS_NUM_THREADS=1 PYTHONPATH=source python source/bench.py development then fresh using NumPy. Run python source/diagnostic.py for the post-hoc ablation. DIAGNOSTIC.txt compares Frobenius NMSE on three new aligned worlds after identical projection of singleton weights. The product control then matches angle addition, so specificity is unsupported.

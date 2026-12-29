# Butterfly and circulant composition
PA21 motivates staged pair rotations. PA29 motivates cyclic structure. Here the circulant residual uses explicit modular indexing. Test both separately on the development world before allowing a hybrid run. The hybrid composes two butterfly stages and an identity-plus-circulant residual. Four butterfly stages and a rank one update match payload size. Fit complete matrices offline. Times include transform construction. Dense MACs and rotation multiplies are separate.

Run PYTHONPATH=source python source/bench.py development then fresh using CPU PyTorch. The aligned teacher deliberately combines both types of perturbation additively.

## Post-hoc diagnostic
Run PYTHONPATH=source python source/diagnostic.py. Three separate aligned worlds compare identical code length and optimizer budgets. Adding the circulant residual from the original input wins on all three against sequential composition (DIAGNOSTIC.json). This isolates the value of including both structures from the ordering claim. The teacher is additive. The original screen decision remains scoped to its registered controls.

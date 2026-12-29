# MA-380 | Conditional adapter fusion

PA54 motivates frozen task adapters with a learned fusion rule. The full and compressed banks each use either static or input-conditioned softmax weights. The output control reconstructs all eight matrices on each call from the same paid basis. The code path combines scores first and adds the mean once because weights sum to one. Equivalence is measured with the same router, separately from training each control.

Run python source/bench.py development then fresh using CPU PyTorch. Payloads include all inference tensors and header. Forward timing includes any reconstruction. MACs count projections, router and weighted sums, with batch-level costs separate. No cached dense bank. The synthetic stress condition removes shared structure.

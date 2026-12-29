# Private adapter corrections
PA18 motivates seeded frozen projections and PA30 motivates separating task-specific changes. This is an offline matrix fitting screen with known task IDs and access to target weights. Select the highest matrix errors after fitting VeRA. Freeze scales for all corrections. Rank one uses 32 floats per private task and gain or rotation uses eight. The full control stores independent rank four factors. Forward timing includes reconstruction and dense application. MAC proxies exclude scale and rotation arithmetic. Regenerated PCG64 basis memory reported separately.

Run PYTHONPATH=source python source/bench.py development then fresh using CPU PyTorch and NumPy.

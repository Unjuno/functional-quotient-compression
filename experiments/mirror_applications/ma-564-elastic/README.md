# MA-564

Use CPU PyTorch and NumPy. Run PYTHONPATH=source python -m unittest discover -s tests then python source/bench.py development and fresh in a scratch copy.

Jointly train all eight widths on one synthetic regression function. Search all 15 interior pairs with endpoints retained. For each budget pick the lowest validation error within its width cap. Test data only scores those choices. Coverage counts budgets no more than .02 NMSE worse than the complete bank. Stress shifts inputs by one and reuses the same model seed.

All, mirror, even and random share training. Direct fits just four evenly spaced widths and nested fits eight without modulation. Fixed update count means direct trains fewer width evaluations. The compact stream includes only retained FP32 gains and all shared matrices. Each replay checks exact prediction equality. Curve, selected and seconds follow increasing budget order. MACs average dense products over budgets, excluding one gain multiplication per active unit when enabled. Times are loaded CPU batches of 1024 inputs.

# Damped oscillator views
Run PYTHONPATH=source python -m unittest discover -s tests then python source/scan.py development and python source/scan.py fresh with one BLAS thread and NumPy.

S4 and S4D motivate structured complex dynamics. HiPPO motivates temporal memory. PA11 motivates functional addressing. Each oscillator is a real pair. The coordinate scales one spectrum only. Gain denotes the additive offset comparator. Fold stores regenerated coefficients in RAM. Scalar multiplication counts cover only the recurrence, with coefficient generation included in direct execution timing.

Effective bandwidth counts one state read and write per step divided by time, not measured DRAM traffic. Dense MACs count projections and selective dot products. Timing includes elementwise work and output stacking, excludes loading and weight fitting. Final state bytes are raw fp32 with shape defined by the model and batch. No training updates.

# Input-conditioned coordinates
PA33, PA25 and PA05 motivate a generator writing short-lived codes. Each context has eight queries. An MLP emits four angles or four fixed-axis gains, eight unrestricted coordinates, or two factors of a rank two update. All generator hidden layers have width 32. The static code is part of the model. Serialize and replay both generator and generated state. Report the projected matrix temporary and deterministic basis cache separately. Wall time includes generation, projection and application. MACs exclude nonlinearities.

Run PYTHONPATH=source python source/bench.py development then fresh with CPU PyTorch and NumPy.

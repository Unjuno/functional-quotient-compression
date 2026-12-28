# MA-1020 | PA311 device-conditioned compilation

Set RAYON_NUM_THREADS=1, QISKIT_PARALLEL=FALSE and PYTHONPATH=source with Qiskit 2.6.3 and NumPy. Run in a scratch checkout with `python -m unittest discover -s tests`, `python source/layout.py development`, `python source/layout.py fresh`.

An initial permutation alters connectivity and routing. Native uses the transpiler default. Portfolio compares default, identity and middle swap with the same noise estimates as Mirror. Independent stores the selected native circuits with local Z readout, omitting global phase. Compact regeneration uses fixed circuit templates, seed, calibration, angle table and 48 choice bytes. Compiled bytes exclude headers. Use the same Qiskit version for regeneration. Compilation time covers eight circuits per target and includes all three attempts for portfolio methods.

Global depolarizing survival is the product of assumed gate survival factors. Derivatives use parameter shifts of the first angle with fixed survival. Report population variance across angles and the analytical contribution from independent 1024-shot shifted observations. Shot counts denote budgets. No hardware sampling or physical calibration.

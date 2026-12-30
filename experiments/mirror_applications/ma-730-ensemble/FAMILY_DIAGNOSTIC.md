# MA-728 and MA-730 | Small ensemble redesign
Post-hoc audit. Run PYTHONPATH=source python tests/check_growth.py for member count, raw bytes and rank4 bytes without a common calibration scalar. The first saving occurs at six retained members. The factorization needs five model-sized vectors before any member scores.

MA-728 failed a two-sided equivalence rule. Mean shifted ECE improved from .05781 to .03551, outside the .02 tolerance. This is not evidence of worse shifted calibration. MA-730 missed the one-sided shifted NLL threshold against packed (.02529 gap). These are different quality failures. The shared limitation is storage at low member counts.

For future development, serialize both representations before selecting. Keep raw selected checkpoints below break-even. Compare lower ranks with raw and rank-one controls using development-only selection, with a one-sided quality gate and independent fresh worlds. Neither locked decision changes.

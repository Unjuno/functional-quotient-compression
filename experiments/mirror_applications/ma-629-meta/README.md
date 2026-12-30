# MA-629

CPU PyTorch and NumPy. Run PYTHONPATH=source python -m unittest discover -s tests then python source/bench.py development and fresh in a scratch copy.

Use 16 fixed sinusoidal features on 64 positions. Recover coefficients by pseudoinverse. Fit dictionaries only on 1024 separate examples. Evaluate nested prefixes of 32, 128 and 512 new signals. Stress uses independent perturbations in all coordinates. VQ stores one 16-center dictionary, PQ four 16-center subdictionaries. Dense adds 4-bit residuals to VQ. Mirror adds the two largest residuals, with packed indices, two signed bytes and one half scale. Direct four and eight use one half scale per row. No entropy coding.

Sizes and curve follow increasing sample count. Synthesis timing includes feature construction and matrix multiplication from expanded state. The fit timer measures coefficient extraction on all 1536 signals, excluding dictionary learning. MACs per signal exclude sine. Common 256 B includes metadata and frequencies/phases. Mirror costs 512 extra fixed bytes plus 5.5 B per signal, direct four costs 10 B per signal.

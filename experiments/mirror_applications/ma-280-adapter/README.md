# Kronecker views
PA23 motivates a two-term Compacter control. Other Kronecker arms share one left factor and use either independent right factors or a shared right factor. Mirror mixes pairs of right-factor rows with one angle and scale per pair. The diagonal control has one scale per row. Low-rank control uses independent rank two maps. This tests fitting known residuals. All entries are available during fitting. Gaussian inputs evaluate functional error.

Run PYTHONPATH=source python source/bench.py development then fresh on CPU PyTorch. Timing includes reconstruction, MAC count covers dense application only.

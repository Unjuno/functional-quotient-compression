Exploratory replay on the same worlds with 1400 updates. No change to the 350-step gate. Run PYTHONPATH=source python tests/extended.py. Mean NMSE below.
aligned mirror 0.00014440674203797244
aligned wide 0.0025328257276366153
aligned direct 0.008868636252979437
aligned full 0.012043400667607784
stress mirror 0.014054320131738981
stress wide 0.015972756780683994
stress direct 0.0013591795407895309
stress full 0.0072427478929360705

The structured advantage persists at four times the budget. Independent exceptions favor direct residuals. This replay does not establish convergence or independent replication.

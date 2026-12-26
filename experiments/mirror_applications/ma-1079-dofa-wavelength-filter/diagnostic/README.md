# MA-1079 AM-01 · Band and filter swap diagnosis

[Design](PROTOCOL.json) · [All 63 rows](RESULTS_CORE.csv) · [Detailed effects](runs/SUMMARY.json) · [Verification](VERIFICATION.json)

After the primary native floor miss, keep all learned state fixed. Compare four real wavelength sets and three partially swapped variants on the same images. These configurations all reuse the already designated locations, with no new selection of trained state. Follow [the parent's setup](../README.md). The following commands run in the MA-1079 folder after the parent artifacts have been reconstructed. The parent verifier uses temporary files. The first command below restores all required parent payloads to the external cache for a clean reproduction.

```bash
python -B verification/restore.py
python -B -m unittest discover -s diagnostic/tests -v
python -B diagnostic/source/contrast.py
python -B diagnostic/source/verify.py
```

The generator and classifier stay unmodified. A small JSON instruction stores the image bands and wavelength inputs. The filter substitution invokes the other six-band context, transfers one filter and keeps the original bias. The two inputs come from different real bands of the same tile. Swapping just the filter breaks spectral consistency on purpose.

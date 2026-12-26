# MA-1080 AM-01 · Readout sharing on Chesapeake

[Protocol](PROTOCOL.json). The original [urban decision](../RESULTS.md) is final. This amendment tests observations from the opened urban panels on a fresh scene-disjoint task. It uses the same physical DOFA model and fixes the same center wavelengths. Only the downstream labels and per-task decoders change.

Data from [ACG](https://huggingface.co/datasets/blossomiao/ACG-Landsat-Sentinel2-Benchmark/resolve/f179cc72696ed1e3eb69e4dda7ddc3240a37137c/README.md) under [ODbL 1.0](https://opendatacommons.org/licenses/odbl/1-0/). Contains modified Copernicus Sentinel data. Landsat data courtesy of the U.S. Geological Survey. Chesapeake Bay land use and land cover, 2024 Edition, [Claggett et al.](https://doi.org/10.5066/P14BEBRC), CC0, merged to seven categories by ACG and aggregated here within 48 × 48 label cells. [Attribution](https://huggingface.co/datasets/blossomiao/ACG-Landsat-Sentinel2-Benchmark/resolve/f179cc72696ed1e3eb69e4dda7ddc3240a37137c/ATTRIBUTION.md).

## Scope

The centers, preprocessing statistics and sensor correction tensors come from the registered [urban preparation](../runs/DEVELOPMENT.json). We only change the seven class names in the trunk metadata and refit the readouts using the new train scenes. The two classification tasks do not share their trained heads. The urban training grids, with the L-red and S-green cells excluded, remain the only images used to calibrate the input model. No attempt is made to infer acquisition dates or geographic distances from anonymous tile IDs.

The eight held scenes appear in two panels per sensor. The matched panel keeps the training spectrum. The crossed panel withholds a sensor's entire middle-band assignment from all fitting and tests it here. Both use the same label masks and pixel aggregation as the primary.

## Method key

| Key | Policy |
|---|---|
| shared | One native head trained with both images at each training site |
| half_mix / half_flip | One image per site, 132 of each family. The second fit receives the other instrument at each site |
| private | Two separately fitted native heads, one per family |
| by_role | The same two heads routed by the middle band |
| mean | Average both independent logit predictions on each image |
| offset | Frozen native sensor correction, a new shared classifier |
| compiled | Two exact three-band lists, reuse the new shared head |
| rank8 | Frozen rank 8 plus spatial mean, new shared head |
| gate / free | Frozen paired diagonal or unconstrained two-channel maps, new shared heads |
| rotate | Frozen paired sensor and wavelength rotation, new shared head |
| constant_S | Retain S sign for both sensors, including during readout fitting |
| inverse_fixed / constant_fixed / zero_fixed | Keep the rotate classifier and invert, fix or remove the rotation during inference |

The summary titled `limited` is the arithmetic mean of the two separate single-exposure mIoUs. The two predictions are never combined or stored together at inference. The bytes for each deployment include the entire head file and its policy and routing table. The fixed sign has the same angle table as the sensor-dependent policy. Removing the rotation uses only the paid rank-8 generator and the rotation-trained classification file. Only the four-image held-spectrum benchmark is used for throughput gates. A separate timing region for classification uses all 193 crops from one sensor as cached token features.

## Reproduction

Use the parent [environment](../requirements.txt), including PyTorch CPU and the exact teacher. Running from this directory with a clean completed checkout and an external cache:

```bash
export MA1080_CACHE="$HOME/.cache/ma1080"
export PYTHONPATH=source:../source
export OPENBLAS_NUM_THREADS=1
export MKL_NUM_THREADS=3
export OMP_NUM_THREADS=3
python -B ../source/settings.py
python -B source/study.py
python -B -m unittest discover -s tests -v
python -B source/reproduce_ch.py
python -B source/check_ch.py
```

The published-run replayer rebuilds the parent generator state if needed using urban training only. It checks the original paid hashes, then reconstructs every Chesapeake feature and readout under the existing freeze. Verification refreshes VERIFICATION.json, including host and time fields. CPU and library differences may affect exact hashes. Test collection includes an artificial-data replay of all method and seed combinations. No model performance follows from that test.

The original sequence before results was `source/physical.py`, `source/decoders.py`, commit, `source/audit_ch.py freeze`, commit, then `source/audit_ch.py run`. The code refuses to prepare new fits or replace a lock on an opened study. Its `resume` option only finishes the same interrupted run. The archive hash includes all pages. Only permitted TIFF pages and locations are decoded, and the two reserved scenes remain unread.

## Report generation

After verification, run `python -B reporting/summary.py` to update [the table](TABLES.md) and [Japanese comparison](EXPLORER.html). Its `--check` mode compares both artifacts to freshly aggregated records. `python -B reporting/screen.py` optionally uses Playwright and local Chromium at three viewport widths. Parent scores transcribed into the interactive comparison come from the original CSV or the separate [post-outcome table](../CROSS.csv) for the conditions first defined after reading urban outcomes. The computed differences always compare two methods within the same Chesapeake panel.

## Group-size sensitivity

The [diagnostic plan](reporting/SENSITIVITY.json) was recorded after group counts became available, before aggregate scores. From this folder, `python -B reporting/sensitivity.py` uses the stored confusion tables to rebuild [leave-one-group results](SENSITIVITY.csv), [class IoUs](CLASSES.csv) and [digests](reporting/SENSITIVITY_CHECK.json). Repeating it with `--check` verifies them. Each row with a minus sign reports the signed change in mIoU, computed within each choice of scenes. `only_` columns use the named group alone. `omit_` columns pool the other seven. The equal-scene column is an unweighted average of the eight individual mIoUs. A training-majority constant uses the class with the largest training pixel count. These are sensitivity checks and have no role in the decision.

## Factor diagnosis after the result

[Design](reporting/FACTORS.json) · [Eighty scores](FACTORS.csv) · [Averaged path differences](PATHS.csv) · [Provenance](reporting/FACTORS_CHECK.json).

The collapse of tree canopy IoU under the native shared head motivated a controlled decomposition. Each of the three switches has its familiar (0) and crossed (1) setting, in order of raster page, normalization statistics and input wavelength list. The bit string in the CSV has three digits. For example, 100 swaps the middle image page alone. The operator changes the list for the whole generator when the third bit changes. Native DOFA uses the joint context, so multiple generated filters and the bias can change together. Other sensor and spatial information stays fixed. The six off-diagonal combinations intentionally include invalid metadata. This is an explanation of the current evaluation sample. No new model or valid candidate is inferred from them.

Run `python -B reporting/factors.py` in the replay environment. Use `--check` to compare the results after recomputing them. All endpoints must match the stored full masks and confusion counts in addition to the metric. For a path from 000 to 111, switch each of the three factors once and compute its incremental change. Report an average over all six orders and the min and max after averaging seeds per order or orders per seed. With only the checked CSV and JSON files available, `python -B reporting/summary.py --check` computes the same allocation by independent subset weights, checks the reported row counts and endpoint means and validates table digests. It also checks the visual report, including the numerical readouts for each individual class and each switch combination.

The separate `python -B reporting/official.py --check` reloads the teacher and verifies the native stem, final feature pool and normalized last-block patch outputs on one tile per scene and list. The post-outcome patch analysis fixes the normalized crossed image and subtracts its familiar-list convolution from its crossed-list convolution. It sums the three single-channel terms and the bias change, then computes the inner product of each term with the total divided by the squared norm of the total. The signed contributions can be negative. The resulting [record](reporting/OFFICIAL.json) refers to the first tile of each scene only.

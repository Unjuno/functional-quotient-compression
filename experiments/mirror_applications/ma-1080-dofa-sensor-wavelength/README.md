# MA-1080 · DOFA sensor and wavelength factors

[Preregistration](PROTOCOL.json) · [Status](STATUS.md)

Test a factor of sensor identity and physical wavelength within a shared spectral patch projection on paired Landsat and Sentinel-2 urban land-cover imagery. This is a new-pair screen in known families. The upstream DOFA code and checkpoint revisions are pinned in the sibling MA-1079 protocol.

The ACG database is available under [ODbL 1.0](https://opendatacommons.org/licenses/odbl/1-0/) at [the pinned revision](https://huggingface.co/datasets/blossomiao/ACG-Landsat-Sentinel2-Benchmark/tree/f179cc72696ed1e3eb69e4dda7ddc3240a37137c). Contains modified Copernicus Sentinel data. Landsat data courtesy of the U.S. Geological Survey. EcoVision labels by Zhang, Huang, Li and Zhou (2025), [paper](https://doi.org/10.34133/remotesensing.0811), [CC BY 4.0 dataset](https://doi.org/10.5281/zenodo.14921585), were merged to seven classes by ACG. We crop to the common central area and aggregate for token prediction. [Source terms and changes](https://huggingface.co/datasets/blossomiao/ACG-Landsat-Sentinel2-Benchmark/resolve/f179cc72696ed1e3eb69e4dda7ddc3240a37137c/ATTRIBUTION.md). No imagery or masks are distributed here.

## Model and evidence boundaries

The frozen DOFA backbone uses all 12 blocks. The original implementation pools patches. This experiment keeps the native patch and transformer layers, interpolates the position grid from 14 to 8 patches per side and applies the original final normalization separately on the 64 output tokens. The shared decoder predicts seven class fractions on each token. Nearest broadcast gives one class over 48 × 48 label pixels. The code computes the exact corresponding pixel confusion from the original class counts, without expanding any predictions. Tokens overhang by the inherited one-pixel convolution padding.

The deployable generator never needs image pairing. Training uses paired images at two endpoint bands to align the sensor responses. For each pair of output channels, the two-vector dot and signed cross summed over train patches determine a Procrustes angle. The two instruments use opposite half rotations. Angle interpolation is a function of the instrument's actual nominal central wavelengths. A fixed head receives its original orientation, the opposite orientation or no rotation in a separate intervention. Compare this with each control's own refitted head.

The rank-8 control keeps each native affine projection's mean over the 256 spatial positions for every output channel. Only fit spectra enter the SVD. Sensor metadata for both grids is charged in the trunk. Compiled inference supports only two specific final lists and is explicitly rejected on all other lists. Sharing two orientation files, emitting dense kernels and keeping those kernels resident are three different storage policies. Our dynamic measurements regenerate the kernels once per call, with no output cache shared between calls.

## Data and split

The source database assigns random task splits. We use only its urban training shard and partition by the supplied acquisition scene group. Each whole scene goes to one split. No scenes are reassigned. No original test samples, public scorer or externally trained segmentation head are used. All aggregate results describe this 128-pixel screening protocol.

[Physical metadata](PROTOCOL.json) comes from the `eo:bands` fields in the representative Landsat and Sentinel-2 STAC entries. The ACG card specifies the band order and sensor families. Their rounded band centers describe the instruments. The pixels have no individual response curves or geolocation records with which to measure pixel-by-pixel alignment. The extraction code opens only the named TIFF pages of authorized splits. Whole archive transfer or hashing does not decode pages.

## Reproduction

Use a clean checkout of the saved research revision with the sibling MA-1079 source in place. Install the packages in [requirements.txt](requirements.txt) for a CPU environment. From this directory the following commands regenerate the licensed inputs and deployable files outside Git.

```bash
export MA1080_CACHE="$HOME/.cache/ma1080"
export PYTHONPATH=source
export OPENBLAS_NUM_THREADS=1
export MKL_NUM_THREADS=3
export OMP_NUM_THREADS=3
python -B source/settings.py
python -B -m unittest discover -s tests -v
```

The original run executed `source/features80.py` then `source/readout.py` during development. It saved the code and development manifest, ran `source/fresh80.py freeze`, committed the lock, then ran `source/fresh80.py audit`. The development commands and a new audit opening are intentionally disabled on the completed revision. Never remove the marker to refit a completed study.

Rebuild the checked cache from a published revision with `python -B source/replay80.py`, then run `python -B verification/check.py` against that cache. The replay verifies the original hashes and does not replace any measurements. Verification refreshes only VERIFICATION.json, including the current host and elapsed time. Rebuilding every tensor byte-for-byte requires the recorded software and hardware environment. A different CPU or linear algebra build can change FP32 results even if classifications match.

No gradients, adaptation on validation or adaptation on the held scenes are used. One paired scene bootstrap covers three subsamples of the same labeled training pool. The CPU timings exclude the input raster decoder, disk reads, preprocessing and model loading. They include batch-specific dense kernel construction and all 12 transformer blocks. MAC estimates include matrix multiplies, convolution and simple application of sensor maps. They exclude elementwise normalization, nonlinearities, and interpolation overhead. The measured times include all of those operations inside the timed call.

## Diagnostic records

The [paired-feature question](reporting/DIAGNOSTIC.json) was written during the fresh run, after inspecting aggregate scene support and before looking at held mIoU. It concerns cross-sensor similarity with matched and scene-shifted patches. It has no effect on the primary decision. After regenerating the cache, run `python -B reporting/paired.py` to recreate [the paired comparison](PAIRED.csv). The script checks the manifest of each input file and that the comparison permutation has no fixed points and never crosses scenes.

[The separate catalog measurement](reporting/CATALOG.json) uses the same actual serializer for one through eight fixed lists. Each list costs one complete kernel and bias with its own sensor-list key. The keys of the first two match the frozen comparator. Further entries represent additional storage and require explicit list dispatch. Run `python -B reporting/catalog.py` to check stored values. No prediction beyond the primary and matched-input controls is implied by that table.

[All methods](TABLES.md) and the [Japanese comparison](EXPLORER.html) are rendered by `python -B reporting/report.py`. The optional `python -B reporting/check.py` uses Playwright and local Chromium to check responsive behavior, data bindings and the absence of external requests.

The initial verification run raised a TypeError when the frozen verifier indexed a filesystem path while independently checking the payload sizes. The [verification wrapper](verification/check.py) implements just that path join and reruns the entire verifier. The frozen original, all gates and original scoring path are unchanged.

The [post-outcome dispatch test](reporting/CROSS.json) uses the verified cache. Run `python -B reporting/cross.py` for [CROSS.csv](CROSS.csv). This comparison is descriptive. No choice from it feeds the primary evaluation.

## Independent label task

[AM-01](chesapeake/README.md) keeps both band configurations and all upstream filters fixed, then replaces the labels and readouts for a new set of ACG scene groups. It tests role-based dispatch, training exposures and rotation signs. See [results](chesapeake/RESULTS.md) and the [interactive paired comparison](../evidence_map/dofa/README.md).

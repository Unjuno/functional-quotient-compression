# MA-1080 · DOFA sensor and wavelength factors

[Preregistration](PROTOCOL.json) · [Status](STATUS.md)

Test a factor of sensor identity and physical wavelength within a shared spectral patch projection on paired Landsat and Sentinel-2 urban land-cover imagery. This is a new-pair screen in known families. The upstream DOFA code and checkpoint revisions are pinned in the sibling MA-1079 protocol.

The ACG database is available under [ODbL 1.0](https://opendatacommons.org/licenses/odbl/1-0/) at [the pinned revision](https://huggingface.co/datasets/blossomiao/ACG-Landsat-Sentinel2-Benchmark/tree/f179cc72696ed1e3eb69e4dda7ddc3240a37137c). Contains modified Copernicus Sentinel data. Landsat data courtesy of the U.S. Geological Survey. EcoVision labels by Zhang, Huang, Li and Zhou (2025), [paper](https://doi.org/10.34133/remotesensing.0811), [CC BY 4.0 dataset](https://doi.org/10.5281/zenodo.14921585), were merged to seven classes by ACG. We crop to the common central area and aggregate for token prediction. [Source terms and changes](https://huggingface.co/datasets/blossomiao/ACG-Landsat-Sentinel2-Benchmark/resolve/f179cc72696ed1e3eb69e4dda7ddc3240a37137c/ATTRIBUTION.md). No imagery or masks are distributed here.

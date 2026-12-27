# MA-1081 · AnySat across sensor and sampling changes

[Protocol](PROTOCOL.json) · [Status](STATUS.md) · [Registry](../IDEA_REGISTRY.csv) · [PA347](../../../docs/phase2/MIRROR_APPLICATION_PRIOR_ART.md)

## Hypothesis

A shared dense readout can use an instrument family and ground-sampling ratio to retain local spatial contrast under coarsening. It should outperform a channel gain of the same size, a sensor-agnostic contrast gain and a fixed spatial view on new pixel sizes. It should transfer from Sentinel-2 to an unseen downstream optical instrument and consume fewer bytes than four independent readouts.

> **Mirror insertion:** this experiment adds `m` to the dense encoder output of official AnySat before a pointwise classifier so that sensor- and sampling-dependent local contrast can be expressed without storing one full classifier per condition.

The shared encoder already uses the correct patch geometry and the modality-specific physical projectors. Each dense output vector has 768 combiner channels and 768 subpatch channels. Let `x` be this 1,536-vector map and `Lx` its residual from a centered 3 × 3 mean with replicated boundary. The proposed update is `x + ((r-1)/2) a[type] * Lx`. The scale ratio `r` is sampled grid spacing divided by the sensor's delivered pixel spacing. The two vectors `a` are fitted on radar and optical inputs. No location-specific learned state is available. A single scalar per type is the cheapest spatial alternative. An ordinary learned channel gate uses the same number of parameters and no spatial operations.

## Prior and scope

[PA347, Astruc et al.](https://arxiv.org/abs/2412.14123) uses distinct projection layers for different modalities. Their transformer processes varying counts of subpatches and reuses weights across spatial scales. We retain the released base model and measure a marginal change at its final interface. The official API uses both a nominal sensor resolution and a transformer patch size in metres. Here the latter stays at 40 m. Central 240 m inputs yield 6 × 6 patches and 24 × 24 dense cells in every condition. We change the delivered spatial sampling by block averaging and repeating observations on the native grid. This controls the pixel information reaching an unchanged encoder. No interpolation recovers a missing native observation.

We use the [MIT-licensed source](https://github.com/gastruc/AnySat/tree/5f6f475e1a22ce5e3a56a5b18f4ed6d24eca2a4a) and the [released encoder](https://huggingface.co/g-astruc/AnySat/tree/63f252119babfe896d200f88631496f86eddacd3). All supported but unused projector weights are accounted separately. All three necessary projectors must stay in the deployable bundle, including SPOT. A model that needs all three cannot claim to reduce those physical copies simply by adding a shared probe.

## Data and credits

[PASTIS-HD](https://huggingface.co/datasets/IGNF/PASTIS-HD/tree/094ef818db3e826ac5ed611cd2ca11106fac7ed3) from IGNF under the [Etalab Open Licence 2.0](https://www.etalab.gouv.fr/licence-ouverte-open-licence/). Source photography and annotations are not redistributed here. The central crop, resampling, grouped target and statistics are our changes. Value-added data processed by CNES for THEIA using Copernicus data and algorithms from THEIA Scientific Expertise Centres. French parcel identification system annotations via IGN. SPOT imagery courtesy of the DINAMIS Couverture France initiative. The delivered SPOT grid is 1 m from 1.5 m imagery. See [PASTIS](https://arxiv.org/abs/2107.07933), [PASTIS-R](https://doi.org/10.1016/j.isprsjprs.2022.03.012) and [OmniSat](https://arxiv.org/abs/2404.08351).

PA347 section 4.1 reports the use of the entire unlabeled PASTIS-HD collection during pretraining. We treat every instrument and location as possibly familiar to the foundation model. We withhold SPOT from **all downstream fitting**, and hold out ratios 2 and 4, two entire geographic tiles and all their labels. Only spatial and temporal index metadata and object digests are needed to choose sites. PASTIS is one growing season. The split does not test generalization across years. Following the PASTIS-specific loader, we use days since September 1, 2018. SPOT is single-date. The Sentinel streams are four-date crops. Only the derived sampling resolutions are controlled synchronously.

## Controls and criteria

The native single probe uses all training data. The private bank has four full classifiers. Evaluate nearest and interpolated dispatch including linear extrapolation. A gain, rank-one residual, scalar contrast, sensor-agnostic contrast, constant-scale contrast and unrestricted logit-space spatial residual test simpler explanations. The proposal also receives zero strength, the other sensor family's code and the wrong fixed scale at inference, without refitting.

Train on ratios 1 and 3 with Sentinel-1 and Sentinel-2. Use native-only dev scores to select one common training budget. No architecture or thresholds change after the split opens. A joint PASS requires .005 mIoU gains on the held-ratio and simultaneous held-instrument/held-ratio panels over the strongest designated simple control along with the reference, intervention, byte, timing and uncertainty gates. See the protocol for all comparisons and support rules. A miss on an eligible point or storage gate is FAIL. PROMISING requires all point and byte gates, and insufficient support can give NOT ESTABLISHED. A measured fixed-budget win would concern learning efficiency and transfer only.

## Reproduction

Use a full clone including the freeze commit. The reference machine uses Linux, CPython 3.12, three PyTorch threads, one interop thread and no CUDA. From the experiment directory, in a clean virtual environment with the pinned dependencies and the Git command available, run

```bash
python -m pip install -r requirements.txt
export MA1081_CACHE="$HOME/.cache/ma1081"
export PYTHONPATH=source
export MKL_NUM_THREADS=3 OMP_NUM_THREADS=3 OPENBLAS_NUM_THREADS=1
python -B -m unittest discover -s tests
python -B source/reproduce.py all --rebuild
python -B source/verify.py
```

The rebuild is a strict CPU replay. It checks content hashes, including floating-point arrays and all saved prediction digests. BLAS and processor changes can invalidate bit parity. The feature store, source checkout, upstream weights and input objects go in the cache outside Git. Allow about 11 GB of scratch space. Use the published [input index](runs/INPUTS.json) and [official export record](runs/BACKBONE.json) for source filenames, immutable pins, measured byte lengths and SHA-256. Use a new cache for an independent run. None of the replay commands replace the checked result files. The paid payload for one policy is `anysat3.st` and its single policy file. The 39 policy exports cover 13 policies and 3 independent fits per policy, with the specified interventions reusing learned weights. Inference loads one export of each kind. Feature caches are a training and evaluation convenience, never an inference shortcut in the full benchmark.

The first step of the original screen used `source/geography.py index`, `source/bundle.py`, `source/geography.py development`, `source/sampling.py train`, `source/sampling.py dev`, `source/encode.py development` and `source/fitting.py`. The lock covers data selection, configuration, pre-opening results, source and tests. `source/audit.py freeze` requires a clean committed experiment. The single opening requires a committed lock and verified paid files. The benchmark evaluates all policies and the encoder, adding three diagnostic intervention paths to the ten required decoder paths. The full measurement includes preprocessing and argmax after array loading. The encoder trace ends at its dense output. Head-only measurements include recalculation of the local residual. Training times capture elapsed optimizer-loop time on a shared CPU. Only the dedicated inference windows are used in the speed gate.

The [diagnostic plan](DIAGNOSTICS.md) was added after development and before opening the evaluation. `source/diagnostics.py` reproduces the linear decomposition. `source/verify.py` recomputes the full CSV, checks the second implementation of inference, replays site-bootstrap intervals from aggregate counts, and independently recomputes latency summaries. It samples the first and last four inputs per cell for native forward parity against cached features. The original extraction additionally compares the full release and deployment on two observations per cell. The test is conditional on two French test tiles. Pixels, seeds and multiple resolutions at a single place do not create independent sites.

[Results](RESULTS.md) · [Tables](TABLES.md) · [Offline comparison](EXPLORER.html) · [Flood study](flood/RESULTS.md)

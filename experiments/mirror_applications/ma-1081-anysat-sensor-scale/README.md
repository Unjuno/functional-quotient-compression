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

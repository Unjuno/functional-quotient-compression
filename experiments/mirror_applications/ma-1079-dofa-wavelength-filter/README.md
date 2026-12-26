# MA-1079 · DOFA wavelength filters

Storage, mechanism and CPU screen. The baseline is the frozen official DOFA ViT-B/16 (PA345) and an ordinary ridge readout on the EuroSAT spatial split. [Protocol](PROTOCOL.json) defines calibration, held band lists, spatial checks, controls, timing and gates before development.

## Outcome map

| Evidence | Scope | Decision |
|---|---|---|
| [Primary](RESULTS.md) | Transfer one fixed classifier across spectra | NOT ESTABLISHED |
| [AM-01](diagnostic/RESULTS.md) | Cross image and filter substitutions at fixed places | Descriptive |
| [AM-02](matched/RESULTS.md) | New places, matched native probes, same compressed generators | **FAIL**, ledger scope |
| [AM-03](residual/RESULTS.md) | Localize the C loss with a paid exception | Descriptive |
| [AM-04](mean_filter/RESULTS.md) | Both lists on new paired sites, preserve a single spatial component | **PROMISING** ordinary mean, **FAIL** for an added orthogonal map |

[Explore the complete study in Japanese](mean_filter/EXPLORER.html). The original primary result stays in place. The independent eligibility threshold passed for AM-02 and AM-04. No combination of the listed outcomes establishes new sensor support.

## H · Hypothesis

Can one orthogonal channel map supply a second bank of useful band filters at fixed footprint? The candidate must both retain native quality and beat simple linear controls at comparable cost.

## Mirror insertion

Replace only the final affine map from the current wavelength and context representation to each flattened 16 × 16 × 768 filter. A pair of coordinates per basis atom drives one direct and one transformed combination. The channel map is learned once by Procrustes in filter space. The upstream encoder, generated bias, trunk and native-trained head stay frozen. A dense linear combination of 2r atoms can always represent this form. Any advantage has to come from storing and using the structure. The equal-byte ordinary alternative stores three extra atoms in place of the channel map. A free map tests whether orthogonality is useful.

## Evidence boundaries

Holdout applies to filter compression and a new downstream probe. The public model may have seen these wavelengths or regions. The test uses nominal band centers and 64 × 64 patches, limited to one instrument family. The closed compiled arm is charged for both allowed adapters. No transfer claim to different satellites. See [status](STATUS.md) and [data and software](SOURCES.md).

## Reproduction and provenance

All commands below run from the experiment directory. Use Python 3.12 with the CPU packages in [FREEZE.json](FREEZE.json), including PyTorch 2.6.0+cpu, torchvision 0.21.0+cpu and timm 0.9.2. The upstream code files have pinned SHA-256 digests. Use an external cache with at least 5 GB free. The scripts use three intra-op threads, single-threaded OpenBLAS and FP32 inference. The small Gram solves use FP64.

```bash
export MA1079_CACHE="$HOME/.cache/ma1079"
export PYTHONPATH=source OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=3 OMP_NUM_THREADS=3
python -B source/common.py
python -B -m unittest discover -s tests -v
python -B verification/replay.py --full
python -B verification/explorer.py
```

The public result is replayable without deleting the audit marker. The verifier obtains all inputs from paid files it rebuilds, recomputes metrics and compares hashes. Exact CPU replay uses the recorded environment. The original development run used `source/native.py` then `source/develop.py`. The committed implementation and selection precede the freeze at `318c53ad7ad7071b758321c67ae896f89cf090e9`. The audit was opened once through `source/audit.py`. This path refuses to replace its marker. Timing samples and hashes are retained in `runs/`. Latency varies with host state.

## Comparisons

Each of the three trained probes is reused across ten generators. End-to-end bytes count one probe and one generator in addition to the common trunk. Head fitting uses 1,760 of 2,200 train images per seed. Every band list is a set of nominal integer nanometer values supplied at inference. The linear baseline has a sorted list of eight reference centers with full filters and holds the closest endpoint outside their span. The private arm pays for three matching center IDs and residual vectors. The closed adapter arm stores both full lists, filters and biases. It supports only that catalog.

The rank-r reconstruction uses the leading output atoms of the calibration responses. A small Gram decomposition avoids storing an entire matrix of responses. Each atom has 256 spatial rows with 768 channels. Rank 8 plus an orthogonal 768 × 768 transform therefore costs approximately rank 11, apart from affine coordinate metadata and labels. The dense application of that map costs 256 × 768² multiply-accumulates per band. The simple controls isolate the cost of using that structure.

The primary readout changes across the three fresh sample draws and remains identical across generators within each draw. The 95% bootstrap interval resamples geographic cells jointly across generators and probes. The best simple control is selected by panel mean accuracy. Its paired interval is descriptive and has no simultaneous coverage guarantee. Gating requires each probe to satisfy both quality floors. Preprocessing timing, file IO and generation at model load are separate from in-memory forward latency. The batch clock includes one fresh generator call on a normalized batch of sixteen. The feature sweep instead generates a kernel once for its entire list.

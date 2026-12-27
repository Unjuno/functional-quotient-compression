# MA-1082 · FAIL · SatMAE grouped projections

## H · Hypothesis

One orthogonal band transform and a shared kernel should compress the two four-band maps, preserve native macro F1 within .015 and gain .005 over the best cheap sharing control. The [protocol](PROTOCOL.json) also requires a margin over the reverse intervention and noninferiority to rank-one residuals.

## T · Facts

[Preregistration](https://github.com/Unjuno/functional-quotient-compression/commit/d6c00f40) preceded implementation. The [freeze](FREEZE.json) in 8dbc8e13 preceded the opening record. ViT-Base takes 96 × 96 inputs. The native downstream ridge probe chose .01 on the 80-image development split. All methods used this penalty. The main fit used 240 training images, with sensitivity subsets of 160 from seeds 108211–108213. No gradient updates. The ten configurations ran on 335 held images selected with seed 108203, covering 94 half-degree cells with a minimum 24.41 km to training and validation. All five earlier MA-1079 site digests matched before excluding their IDs. Nine classes remain. Pasture has zero support and contributes zero to the registered ten-class macro F1. Highway has only 15 examples.

| Method | Macro F1 | Accuracy | Projection B | Batch projection ms | Full ms |
|---|---:|---:|---:|---:|---:|
| Native 12 heads | .80264 | .90746 | 1,975,584 | 5.329 | 2028.5 |
| Arithmetic tie | .78416 | .90448 | 1,189,152 | 5.462 | 1449.2 |
| Wavelength affine | .76250 | .87463 | 1,189,320 | 5.526 | 2000.2 |
| Diagonal gain | .77287 | .88657 | 1,189,248 | 5.405 | 2086.0 |
| Rank-one residual | .77225 | .89254 | 1,197,480 | 6.081 | 1825.7 |
| Unrestricted mixing | .77611 | .88955 | 1,189,344 | 6.601 | 2126.6 |
| Orthogonal View | .77971 | .89851 | 1,189,272 | 5.923 | 1539.1 |
| Reversed View | .34958 | .45672 | 1,189,280 | 6.275 | 2025.8 |
| Native without channel code | .67161 | .79104 | 1,975,592 | 5.296 | 2006.6 |
| Native 16 heads | .80771 | .91642 | 1,975,584 | 5.179 | 2071.9 |

Median CPU times use four images and three threads. Full windows ran seven rounds per method. Projection windows ran 51. The trunk dominates, and timings vary substantially even between controls with identical convolution costs. A shorter full median alone provides weak evidence for acceleration. View adds 147,456 MACs per image to native's 40,303,289,856, increasing the isolated projection median by 11.1%. Raw rounds are in [TIMING.json](runs/TIMING.json).

## D · Registered decision and interpretation

**FAIL.** All support and storage checks pass. View reduces projection bytes by 39.80%, but reduces deployment from 342,551,136 to 341,764,824 B, only 0.23%. The arithmetic tie saves an additional 120 B and has higher observed F1. View misses the .015 native tolerance and the .005 margins against tying and unrestricted mixing. Lower paired bounds miss zero for the simple-control gate. The 2,000 paired spatial resamples yield View minus native −.02293 [−.0670, +.0180] and View minus tie −.00445 [−.0383, +.0256]. Point-gate failure does not establish population inferiority. The three subsample F1 values are .7623, .7385 and .7369 versus native .7664, .7685 and .8030.

## C · Counter-hypothesis and diagnostics

The native channel encoding and the centered downstream linear probe may absorb much of the effect of simple sharing. The orthogonal fit improves relative kernel error from .388/.405 with arithmetic tying to .315/.329. Held projection activation errors change from .680/.668 to .681/.655. Better reconstruction of weights does not ensure improved classification. Reversing the transformation with the same probe costs .43014 F1. That sensitivity cannot establish an advantage over simple tying. The free control starts at the arithmetic mean while View uses an aligned mean, so their contrast includes a change of shared kernel.

Highway F1 fell from .6667 to .4615 for both tie and View. This single class accounts for .0205 of the .0229 macro gap to native, with offsets among other classes. This is a post-outcome decomposition and no class is dropped.

## U · Unresolved

No test of pasture, temporal generalization, arbitrary new band sets, pretraining exposure, learned end-to-end adaptation or converged capacity. The official Base factory uses 12 heads while the MVRL metadata specifies 16. Both native forwards match the pinned source implementation under the corresponding setting. Tensor shapes alone cannot determine which was used in training. Compressed variants were evaluated only with the registered 12-head architecture.

[Verification](VERIFICATION.json) includes 11 tests, 150 fresh forward comparisons across development and test, 13,400 predictions, 36 exported probes and ten patch payloads. [All scores](RESULTS_CORE.csv) · [Cell contrasts and projection errors](runs/AUDIT.json)

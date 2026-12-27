# MA-1083 · NOT ESTABLISHED · corrected CROMA bridges

## H · Hypothesis

For each of six joint layers, one physical projection plus sixteen head-specific orthogonal transforms should realize the SAR query and optical key roles within .010 native mIoU, beat simpler controls by .005, preserve water IoU and paired retrieval, and fit in 55% of native connector bytes. See the [protocol](PROTOCOL.json).

## T · Facts

CROMA Base retained both sensor encoders, GAP readouts, all values and outputs, and the joint transformer. Only the paired query and key maps changed. The probe was fitted by weighted ridge on 58 training crops. The 18-image development set selected penalty 10 and threshold .4 in the corrected trial. Each 64 × 64 crop yields 64 tokens, each predicting a constant 8 × 8 label. No gradient updates. Speckle seeds 108311–108313, event-stratified bootstrap seed 108310 and 2,000 draws. The primary 37 previously unused images came from Sri Lanka (5) and USA (32). The 57-image replay also includes Pakistan. These are two separate estimates.

**Correction.** Original inference normalized across tokens instead of features. The independent check rejected the original run. [Incident record](INCIDENT.md) and [invalid estimates](incident/RESULTS_CORE.csv) preserve the failure. AM-02 was filed in 353ea51c before the new images. The [corrected freeze](FREEZE.json) was committed as effe4137. The original and corrected exports have identical bridges and common weights. Only the corrected scores below are interpretable. The previously seen 57 inputs cannot constitute fresh confirmation.

| Connector | Bytes | New mIoU | Water IoU | Native readout mIoU | Replay mIoU | Projection ms | Full ms |
|---|---:|---:|---:|---:|---:|---:|---:|
| Native | 28,312,496 | .79415 | .62597 | .79415 | .55385 | 19.37 | 749.84 |
| Tie | 14,156,264 | .79173 | .62270 | .78819 | .56316 | 19.04 | 737.70 |
| Gain | 14,193,576 | .78435 | .60929 | .78746 | .55933 | 20.48 | 718.69 |
| Rank 12 | 15,042,848 | .81381 | .66165 | .78580 | .56930 | 22.46 | 723.97 |
| Free | 15,041,464 | .79947 | .63565 | .78788 | .55770 | 21.84 | 729.77 |
| View | 15,041,464 | .76555 | .57363 | .78288 | .55343 | 21.29 | 770.47 |
| View + rank 48 | 18,582,256 | .83026 | .69183 | .79076 | .5558 | 26.56 | 709.18 |
| Tie + rank 60 | 18,581,800 | .82634 | .68456 | .79123 | .56575 | 24.80 | 768.74 |

Transpose with the original View probe scored .73539 on the new sites. [All 54 confirmation rows](RESULTS_CORE.csv) and [54 replay rows](REPLAY.csv) include the interventions and date strata. Median CPU time per four crops uses 41 projection and nine full rounds, three threads. View costs 467,140,608 connector MACs per crop versus 452,984,832 native. Total principal MACs rise from 12.020G to 12.034G. The deployed size falls from 777,505,720 B to 764,234,688 B, 1.71% overall despite 46.87% fewer connector bytes.

## D · Decision and interpretation

**NOT ESTABLISHED.** Confirmation falls short of three events and 50 sites. The mean directional clean R@5 is 9/74 (.12162) versus a required value above 5/37 (.13514). Replay R@5 is 3/57 against a floor of 5/57. Retrieval comes before the bridge and is unchanged by construction. Even without eligibility, View misses the clean margins to native and all four simple controls on the new sites. Relative to native its mIoU difference is −.02860 [−.07177, +.01011]. Against rank 12 it is −.04826 [−.11780, +.01274]. These intervals condition on the observed events. They do not establish population inferiority.

## C · Counter-hypothesis and controls

Ordinary private residuals may explain the recovery. With matched MACs and coefficient counts, View plus rank 48 beats rank 60 by .00392 [−.00478, +.01162] on new sites but loses by about .010 on replay. Both use more bytes than rank 12. A native readout without refitting reduces the apparent improvement of View plus rank 48 over native from +.03611 to −.00339 on new sites. The registered comparisons do not support a Mirror-specific gain or a minimum residual budget.

The shift moves the optical window eight pixels, with View minus native −.04145 on the confirmation. The mean gap under three synthetic speckle draws is −.02405. The original apparent improvement when mismatching optical images disappears after correcting the readout. Native mIoU falls from .79415 to .45371 on new sites and .55385 to .4715 on replay. The misnormalized results cannot support a mechanism claim.

## U · Unresolved

On the new same-day USA sites, View minus native is +.00092, versus −.10760 on the five Sri Lanka sites with a two-day difference. One Sri Lanka site supplies 95.43% of that country's positive pixels. The [post-outcome concentration check](CONCENTRATION.csv) leaves all sites in the official estimates. Geography, timing, radiometry and water prevalence are confounded. The experiments do not resolve speckle physics, cross-country generalization, fine flood boundaries or independent capacity.

[Verification](VERIFICATION.json) · [Confirmation intervals](runs/AUDIT.json) · [Replay intervals](runs/replay/AUDIT.json)

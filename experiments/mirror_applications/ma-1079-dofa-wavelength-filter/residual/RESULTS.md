# MA-1079 AM-03 · A small exception localizes most of the gap

**D · DESCRIPTIVE.** This is an intervention motivated by previously measured outcomes on C. None of its observations provide a new test. The [AM-02 decision](../matched/RESULTS.md) stands.

## H · Hypothesis

On C, replacing the filter at 705 nm will recover at least half the accuracy gap between the orthogonal view and DOFA. A rank-4 residual may suffice. The [plan](PROTOCOL.json) limits gap ratios to original losses of at least three percentage points.

## T · Facts

The same 461 locations and three native matched readouts were used. Each row below summarizes three predictions per image. The comparison holds all other weights, including the original contextual bias, fixed. Exact replacement of all eight other filters leaves only 705 nm compressed. Partial repairs add FP32 factors from the original teacher-minus-compressed matrix in 256 × 768 layout. Biases and the C+D dispatch and heads are included. The D output was checked for identity in all 20 repairs.

| Generator | Original | Rank 1 | Rank 4 | Rank 16 | Exact 705 | Exact other eight |
|---|---:|---:|---:|---:|---:|---:|
| Orthogonal | .70860 | .79248 | .79103 | .79248 | .79320 | .74910 |
| Rank 8 | .68185 | .77946 | .78380 | .78380 | .78525 | .74042 |
| Rank 11 | .80622 | .81996 | .82068 | .82285 | .82285 | .80333 |
| Free map | .80911 | .82068 | .82430 | .82357 | .82285 | .80550 |

The native and closed-pair accuracy was .81345. For the orthogonal view, exact 705 replacement adds 786,680 B and 8.46 points (95% paired geographic interval +4.51 to +12.34) for 80.69% gap closure. Rank 4 adds 16,688 B and closes 78.62%. Rank 1 adds 4,400 B and closes 80.00%. Replacing the eight other filters adds 6,291,720 B and closes 38.62%. Component effects need not add linearly. The rank-1 patch drops relative pooled feature error from .09800 to .02558 even though the relative kernel error remains .06152. The initial and corrected class agreement with native were .82357 and .94577.

The rank-1 correction also improves plain rank 8 by 9.76 percentage points. Rank 11 plus 4,408 B reaches .81996, using 351,986,482 B for the pair. The free map plus 4,400 B reaches .82068, using 351,989,094 B. Rank 11 and the free map were already near the reference before intervention. No gap ratio was computed for those arms.

## Interpretation and C · Counter-hypothesis

The known wavelength response is a large source of the loss. Cheap corrections help several ordinary baselines. This does not establish any orthogonal advantage. An exploratory measurement found absolute cosine .99850, .99644, .99004 and .97500 respectively between the leading spatial residual mode and the constant field in table order. A shared affine projection of each channel's spatial mean might account for the same effect, without a private entry per known wavelength. That claim requires an independent test.

## U · Limits and verification

The band was singled out after C was observed. Recovery depends on access to native filter values for the exact C list. The cases reuse the same features and labels for comparison and cannot certify new-sensor performance. [All 78 rows](RESULTS_CORE.csv) and [timing/provenance](runs/SUMMARY.json) include zero optimizer updates. Wall time was 335.28 s. [Verification](VERIFICATION.json) regenerated all 20 exceptions byte-for-byte, replayed 48 images per condition and recovered every class with independent FP64 scoring. Maximum score difference was 1.07 × 10⁻⁵ and maximum metric difference was below 2.23 × 10⁻¹⁶. Three tests passed.

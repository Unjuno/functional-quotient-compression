# MA-1084 • FAIL on bidirectional superiority

## H — Hypothesis
A fitted orthogonal target coordinate on shared rank-96 decoder tables can improve standardized MAE by at least 1% over every alternative in both directions while shrinking the native two-direction payload.

## T — Facts
Protocol 4b4e4b35, freeze 0d610b4e. TerraMind v1 Tiny, two native pixel tokenizers, raw radar ↔ optical. Five development sites followed by 32 distinct TerraMesh validation sites across shards 1,10,20,30,40,50,60,70. Seeds 108400 + shard. Acquisition dates differed by 0–7 days (median 3, one same day). Generated images were scored against observed crops. Native paired MAE beats within-batch shifted targets (radar .63201 vs 1.09432 and optical 1.55867 vs 1.64541). The optical margin is small.

| Method | Radar MAE | Optical MAE | Combined bytes |
|---|---:|---:|---:|
| Native | .63201 | 1.55867 | 2362014836 |
| Shared96 | .62103 | 1.46015 | 2350292156 |
| Free block | .61852 | 1.45579 | 2350304508 |
| View | .62160 | 1.44751 | 2350304508 |
| Reversed rotation | .62160 | 1.37057 | 2350304516 |

All nine methods, standardized band biases, RMSE, pooled-channel distances and timing in RESULTS_CORE.csv. View reduced table bytes by 49.63% and total bytes by 0.496%. View processed 2.24 radar and 2.35 optical windows/s vs native 2.09 and 2.15 on CPU (3 threads, batch four). Native always first. Timings are descriptive. Identical dense logit work of 47,185,920 MACs per sample plus trunk and four diffusion steps. All weight fits together took 1.44 s, zero optimizer updates.

## D — Interpretation
FAIL. View loses the radar comparison with cheaper Shared96 and same-byte free block. Leaving any single shard out preserves the loss against free block on radar and reversed rotation on optical. The contrast with Shared96 changes sign in both directions under these deletions. No bidirectional Pareto advantage established.

## C — Counter-hypothesis
Ordinary projection changes sampling and may reduce excessive optical variation. Reversing the fitted rotation increases relative optical weight error from .278 to .465 while reducing pixel MAE and bringing the ratio of between-site spread to observed spread from 1.187 to 1.014. It leaves radar unchanged by construction. This weakens the explanation based on preserving fitted geometry. Causality remains open.

## U — Unresolved
One draw per site, 64px windows, four diffusion steps, possible pretraining overlap and asynchronous acquisitions. No full-budget FID, independent capacity, input-target disentanglement, memory reduction at runtime or hardware speedup claim. The reversed intervention is exploratory and requires independent confirmation.

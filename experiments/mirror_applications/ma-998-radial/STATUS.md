# MA-998

H (hypothesis) Pre-basis distance warping reduces held force MAE at least 5% over embedding, gain and shift while matching embedding energy accuracy at lower bytes.

T (fact) Seeds 99801–03. 30 training pairs with 32 samples each, six held diagonal pairs with 128 each. Adam 400 updates. Primary .08 equilibrium jitter means in synthetic units.

|method|bytes|energy MAE|force MAE|CPU us/pair|
|---|---:|---:|---:|---:|
|shared|192|.14933|.15463|.852|
|embedding|1984|.06176|.08456|1.531|
|gain|288|.10193|.16543|1.967|
|shift|240|.13332|.13705|1.674|
|flat|480|.17226|.18309|1.866|
|FiLM|1728|.06390|.11002|1.070|
|Mirror|288|.09619|.14186|1.083|

D (interpretation) FAIL. Mean covariance discrepancy about 3e-7. Shift alone has lower force error and fewer bytes. Without jitter Mirror still trails embedding .09969 vs .02630.

C (hypothesis) The teacher separately changes energy depth, which a distance warp alone cannot freely adjust. Different optimizer budgets may affect the ranking.

U (unknown) Actual chemical transfer, multi-neighbor interactions and convergence. This screen does not assess pretrained MACE or NequIP.

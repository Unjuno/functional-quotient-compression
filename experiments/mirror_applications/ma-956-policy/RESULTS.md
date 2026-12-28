# MA-956

H (hypothesis) Four learned reflection axes preserve 8-shot accuracy within one point of native and beat equal or cheaper deployed controls by over one point.

T (fact) Seeds 95601–03. 64 domains, 200 Adam updates, 512 held examples each under sixfold nuisance scaling. Same native fit compiled per method.

|policy|bytes|8-shot accuracy|64-shot accuracy|8-shot us/example|
|---|---:|---:|---:|---:|
|native|296|.92882|.99353|.00580|
|fp16|168|.92881|.99351|.00585|
|uint8|104|.92865|.99290|.00743|
|uniform 4|72|.90470|.95376|.01015|
|uniform 2|56|.80119|.82256|.00907|
|shared|44|.68589|.68241|.00526|
|oracle|296|1|1|.00546|
|Mirror|72|.92162|.97165|.01082|

D (interpretation) PROMISING for primary storage versus quality. Gains over equal bytes were 1.88, 1.75 and 1.44 points. Native loss averages .72 points but exceeds one point on seed 95602 and grows to 2.19 points at 64 shots. Mean primary time is 1.87 times native.

C (hypothesis) Ordinary scalar clustering explains this result. The teacher has exactly four clusters. No Mirror-specific discovery claim. Optimizer and training budget are shared.

U (unknown) Nonclustered axes, adaptive range quantization, unseen domains and full SEMoLA transfer.

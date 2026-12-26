# MA-1076 · Static item views

**H.** Hot movie rotations should retain useful quality and gain speed at bounded physical storage.

**T.** Two disjoint MovieLens 32M samples, K=64/256/1024, 34 deployments in each of six late panel-seed blocks. Frozen [settings](FREEZE.json), [results](RESULTS.md), [verification](VERIFICATION.json) and [CPU decomposition](decomposition/RESULTS.md).

**D.** NOT ESTABLISHED for GPU. CPU joint test FAIL. Converting angles to vectors passed the isolated CPU conversion gate in 6/6, but the rotation lost against the strongest compact AUC control in all six. At K=1024 and batch 512, conversion sped up that predictor 1.365–1.582× for 32,942 B extra.

**C.** Avoiding redundant decoder rows works for unrotated DHE too. A stored gain or full private vector costs exactly as many bytes as the stored rotation.

**U.** [CUDA and counter evidence](DEVICE.md), optimized TT-Rec, cache behavior under live distribution changes and other services remain open.

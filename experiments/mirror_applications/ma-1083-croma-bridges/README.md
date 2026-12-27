# MA-1083 · CROMA cross-attention bridges
**Read [INCIDENT.md](INCIDENT.md) first.** AM-02 corrects an inference normalization error. The first study is kept under incident/. The top-level table uses only the 37 new sites. REPLAY.csv is an independent table for corrected evaluation on the 57 previously observed inputs.

[PA346](https://papers.neurips.cc/paper_files/paper/2023/hash/11822e84689e631615199db3b75cd0e4-Abstract-Conference.html) already uses contrasting and fusion. [CROMA](https://github.com/antofuller/CROMA/tree/59505a6bcadbf36ba20767270154bf9f3067c5e7) computes dense joint features by taking queries from radar and context from optical imagery. This study asks whether a compact directional transformation between those two projection roles can save actual bytes. The values and the modality-specific encoders stay private.

[Protocol](PROTOCOL.json) · [Status](STATUS.md)

## Controls and data

The pinned [base release](https://huggingface.co/antofuller/CROMA/tree/0dd28e3d633bd6715856ae9890e8c49360040598) uses separate 6-layer radar and 12-layer optical encoders, pooled feed-forward readouts and six joint layers. Per head, solve an orthogonal Procrustes fit of optical keys to transformed radar queries. Average after undoing the transform. Run both projections from this shared map, transforming the optical output only. A head-specific unrestricted matrix uses the same aligned base. A conventional low-rank correction uses an arithmetic base. [AM-01](AMENDMENT.md) adds an equal-coefficient comparator after development and before test. Rank60 is a diagnostic outside the primary gate. The shared kernel and all transforms count toward bridge bytes. Layer normalization, value and output matrices and both sensor stacks remain in the common file.

[Sen1Floods11](https://github.com/cloudtostreet/Sen1Floods11) v1.1 hand-labeled imagery is accessed via the public Google Cloud bucket. Bonafilia et al., CVPR Workshops 2020. Files are referenced by generation and checked against provider digests. No source raster is distributed. Event dates come from the official metadata recorded with the MA-1081 flood inventory. MA-1083 removes all images in that inventory. The sites are new but the event names were studied before. Alignment here means a shared raster grid. Subpixel registration and exact image timestamps are unverified. Spatial exclusion uses Earth chord distance as a conservative lower bound on surface separation.

The mixed-sensor image shift moves the optical sampling window eight pixels east while keeping labels fixed. Mismatch substitutes the preceding optical crop within each event, including wraparound. The similarity target remains the original order. The retrieval stage uses separate GAP features before any bridge. Its score is identical across the nine downstream policies by construction. Synthetic speckle is applied to radar only. Event-conditioned site resampling and event omissions use the same site set across methods. Aggregate confusion sums weight valid pixels, then average class IoUs.

## Reproduction

Use Python 3.12 with requirements.txt. Set EO to a scratch path with several GB free. The helper checks the generation-specific inputs and release files. The pinned catalog snapshots must agree with the public listing for a fresh download. A change in the live listing requires the original snapshot or replay directly from the committed object manifest. No training weights, images or raw label rasters are committed.

```sh
export PYTHONPATH=source OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=3 MKL_NUM_THREADS=3
python -B source/fetch83.py
python -B -m unittest discover -s tests
python -B source/verify83.py --rebuild
python -B reporting/concentration.py
```

The original flow was train83.py, development review, amendment, train83.py again, commit, audit83.py freeze, commit, audit83.py audit, verify83.py --record. The verifier replays the full fit in a temporary directory and scores stored weights again. With --rebuild it reconstructs the scratch exports in place and checks their hashes. The timing file is retained. Time measurements use the first clean batch and a rotating method order. The bridge-only timer evaluates the Q/K maps on the same shape of stem outputs at every layer, excluding normalization and attention. The joint timer uses precomputed stems. The full timer starts with read-in crops and includes normalization, both stems, GAP readouts, joint blocks and binary patch predictions. Timing excludes I/O, setting the active method and retrieval gallery construction. MACs cover principal projections and attention products, excluding reductions and nonlinearities. All outcomes use reloaded FP32 payloads.

[Results](RESULTS.md) · [Verification](VERIFICATION.json) · [All 54 rows](RESULTS_CORE.csv)

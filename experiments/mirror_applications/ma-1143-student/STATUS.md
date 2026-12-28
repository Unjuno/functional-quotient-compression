# MA-1143

H (hypothesis) Adding physical coordinate supervision to action distillation improves deployable control over the same two-coordinate student trained on action alone.

T (facts) Three seeds 114301–114303, two held wheel inertias, 864 episodes per method. No speed failures. Teacher uses privileged parameters only for labels and a separate diagnostic.

|Student|Return|Slip %|Success %|Bytes|CPU µs|
|---|---:|---:|---:|---:|---:|
|Fixed|-.46599|9.199|100|136|.7|
|Direct|-.73442|5.579|0|1868|.7|
|Context|-.41208|.795|100|1936|1.1|
|Action|-.41109|.964|100|1936|1.4|
|View|-.41052|1.041|100|1936|1.4|

D (interpretation) NOT ESTABLISHED. Privileged reference return -.45097 clears the fixed control on fresh data. View leads action by .00057, below .005, with higher slip and equal bytes. No promotion.

C (alternative) The shared analytic drive law supplies a strong prior. Its exact-parameter teacher nearly eliminates slip (.037 percent) but achieves only 66.67 percent success. Students can trade higher slip for tracking, so the teacher does not bound return.

U No native concurrent reinforcement learning, critic or legged deployment. Two inertia conditions share training and random streams. Student inference excludes physical parameters.

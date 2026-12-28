# MA-1145

H (hypothesis) A single latent preserves balance under independent dynamics shifts at lower storage than explicit physics identification.

T (facts) Seeds 114501–114503. 144 paired episodes per engine and method. Eight held combinations of length, mass and damping. Actuator efficiency also changes inside episodes.

|Controller|B|MuJoCo reward|Euler reward|Falls MJ / Euler|MJ µs|
|---|---:|---:|---:|---:|---:|
|Fixed|136|.95682|.95715|2 / 2|1.0|
|Explicit ID|1492|.97941|.97998|0 / 0|6.5|
|Two latent|1440|.98260|.98325|0 / 0|3.1|
|Contrast|1816|.96405|.96418|0 / 0|2.7|
|GRU|1456|.95714|.95254|6 / 7|12.5|
|View|1404|.97817|.97861|0 / 0|2.8|

D (interpretation) NOT ESTABLISHED. View meets the mean numerical gates and saves 88 B versus explicit ID. Two coordinates cost 36 B more and beat View on every seed in both engines. No evidence of increased capacity.

C (alternative) One latent approximates correlated feedback gains. Seed 114502 loses more than .01 versus two coordinates in both engines. The mean hides that miss. Identical equations and disturbances mean engines do not provide independent replication.

U No native legged model or physical deployment evidence. Simulated absence of falls does not establish hardware safety.

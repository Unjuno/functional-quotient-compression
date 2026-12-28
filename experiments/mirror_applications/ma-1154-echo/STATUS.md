# MA-1154 · FAIL

H (hypothesis) — Private corrections on a shared response improve measured waveform and decay reconstruction over sparse coding at equal cost.

T (fact) — Freeze 7b7863e0. Hotel conference room 2, Q301 and L227 with seeds 115401–03. Four calibration and twenty encoded recordings each. Three tests and 48 reload checks.

D (fact) — Average NMSE, total bytes per room and per-waveform private charge.

|Taps|Private B|Room B|Mirror|Standalone|Retrieval|
|---|---:|---:|---:|---:|---:|
|0|6|64124|.9904|.2556|.9346|
|64|390|71804|.5941|.2359|.5840|
|512|3078|125564|.2633|.1455|.2586|
|2048|12294|309884|.0640|.0446|.0627|

Standalone pays 40 fewer bytes per room. Retrieval pays 192020 more. At 512, Mirror takes 65.5 µs vs standalone 23.6 and RT60 errors are .882 vs .781 s. Late-only NMSE .810. Raw payload 1280004 B. Template alone gives .152 s decay error despite near-silence-level waveform error. L227 target extrapolated RT60 averages 1.826 s.

D (interpretation) — FAIL. None of these budgets recovers the template cost on waveform quality. Decay and waveform objectives diverge.

C (counter-hypothesis) — Correcting isolated large taps can disrupt the energy envelope. Sharing could require denser enrollment or explicit envelope preservation.

U — Observed signals only, repeated rooms across experiments, unknown materials. No native field, spatial generalization or reliable long-tail measurement beyond one second.

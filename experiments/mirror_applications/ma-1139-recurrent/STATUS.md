# MA-1139

H (hypothesis) Explicit angle modulation on implicit recurrent state improves tracking without destabilizing wheel contact.

T (facts) Seeds 113901–113903. 432 episodes per method. All 52 writable bytes, no speed failures. Dynamics changes at steps 80 and 160, command reversal at 120.

|Method|Return|Slip %|Success %|Post-switch error|Bytes|CPU µs|
|---|---:|---:|---:|---:|---:|---:|
|Implicit|-.69037|3.116|44.44|.711|2772|1.3|
|Refit|-.73477|3.152|31.94|.783|2772|1.3|
|FiLM|-.72143|2.895|34.26|.761|2876|1.6|
|Gain|-.68076|3.090|42.82|.696|2876|1.9|
|View|-.71537|3.547|53.01|.753|2876|2.1|
|Zero|-.69037|3.116|44.44|.711|2876|1.5|

D (interpretation) FAIL. Gain has better mean return at equal cost. Bypassing rotation recovers implicit performance. Higher terminal success coexists with worse episode tracking. No additional observations enter the controller.

C (alternative) View beats implicit on return in two seeds. Seed 113901 alone loses .145 return and raises slip by 2.03 percentage points. As in MA-1138, one training seed reverses mean slip. This supports testing tail stability separately before further wheel variants, without establishing a common physical cause.

U Single-wheel imitation without native A-NC, real hardware, or evidence of increased capacity. Next family changes the target to predictive dynamics across morphologies.

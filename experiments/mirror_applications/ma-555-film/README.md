# MA-555

CPU PyTorch and NumPy. Run PYTHONPATH=source python -m unittest discover -s tests then python source/bench.py development and fresh in a scratch copy.

Train 128 state transitions with task cue. Freeze. Fit on 96 transitions with blank cue, using external task IDs. Test on the other 32 with blank or conflicting cue. Stress repeats the same fitted model and is not independent evidence. All active interventions start as identity. Conditional scale and shift follow each attention and MLP input norm on both tokens. Final norm stays fixed. Adapter adds a rank-one linear residual at both tokens after the first attention. Cue adds a learned task embedding only to the first token.

Costs include the full executor. MACs count dense products per query, including unmerged factor reconstruction. Extra scalar multiplies are separate. Timing includes only loaded forwards on 32 cases. Peak absolute logits and finite checks are numerical diagnostics. No natural domain claim.

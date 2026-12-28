# MA-1142 | Slip-triggered private correction

CPU PyTorch. From here run

```bash
export PYTHONPATH=source
python source/fallback.py development
python -m unittest discover -s tests
python source/fallback.py fresh
```

Use the MA-1138 simulated wheel dynamics. The selector reads only current measured wheel and body speeds. For slip magnitude above .25 it invokes either a fixed brake, learned residual, or specialist. Slip metric uses .35. Ridge fits the residual on four features and the independent specialist on 23 history values, command and intercept. Both use only high-slip training samples, with training-only teacher targets. Always and solo remove the selector. The contrastive prototype loss is training only.

Fallback fraction counts active control steps over the whole episode. Branch evaluation indexes only selected rows. Estimated MACs count linear maps and active corrections. Batched CPU timing includes indexing. Both strata reuse the same fitted weights. Training and joint calibration times repeat across rows and must not be summed. Persistent payload uses a 128-byte header plus all inference state. History uses 96 additional writable bytes.

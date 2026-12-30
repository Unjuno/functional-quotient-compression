# MA-570

Run PYTHONPATH=source python -m unittest discover -s tests then python source/bench.py development and fresh from a scratch copy with CPU PyTorch and NumPy.

Reuse a frozen random pre-norm Transformer four times. Fit only post-block rank-four maps with 250 full-batch Adam updates on cached teacher states. Static uses step-specific diagonal gains, independent uses separate pairs of factors, input generates gains from the initial input, mirror uses each current block output. Teacher uses the mirror equation or static stress. Test free-running on new inputs. Normalize final squared error by mean squared change from the original input.

All executions compute four steps. Halt is an optimistic oracle diagnostic using the target to choose among tied exits. Its timing excludes oracle choice and charges the complete trajectory. No deployable adaptive speed claim. Matrix products per sequence include attention and dynamic projections but omit activations and elementwise products. Loaded timing covers 512 sequences.

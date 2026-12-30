# MA-552

CPU PyTorch and NumPy. Run PYTHONPATH=source python -m unittest discover -s tests then python source/bench.py development and fresh in a scratch copy.

Predict a residual MLP output with task-specific affine modulation before ReLU. Train on 32 inputs per task for 350 updates. All models see the same inputs and backbone. Common teacher uses a tanh generator. Eight known exceptions get an additive perturbation with matched expected element variance across structured and independent conditions. Exception IDs are supplied and paid. Compare plain widths 8, 10 and 12, width 8 with dense exception vectors, and a complete bank. Same-width models start from the same generator. Full does not store descriptors.

Test on 128 new inputs per task. Error is squared prediction error divided by global teacher residual energy. Subset means share this denominator. Step 75 is a fixed diagnostic, never used for selection. Timings include regeneration for all 32 tasks and 4096 queries from loaded parameters. MAC per generator bank and per backbone query exclude nonlinearities and 16 affine multiplies per query.

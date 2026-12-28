# MA-773 · Ordered reversible schedules

PA199. Each atom adds tanh of a linear transformation of one half to the other. Axis parity is fixed by the signed address magnitude. Reverse the order and negate each sign to invert. Stack cancellation removes adjacent inverse operations while compiling. Native simplification repeatedly deletes adjacent inverse pairs. Both serialize their final programs. Raw addition uses the original input for every delta and the opposite signs for the attempted inverse.

    export PYTHONPATH=source OPENBLAS_NUM_THREADS=1
    python -m unittest discover -s tests
    python source/inverse.py development
    python source/inverse.py fresh

Header includes version, mode, count and lengths. All int8 program entries and float32 weights are charged. Independent stores each matrix occurrence. Median of five full round trips excluding loading. Reference evaluates the original programs in float64 with the same quantized weights. Accidental cancellations can occur even with zero inserted pairs.

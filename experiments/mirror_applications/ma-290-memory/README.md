# Temporary expert state
PA25 and PA05 motivate writing expert parameters from support examples. The expert ID indexes a grouped batch, with no learned router. Mirror writes a least-squares rotation using dot and signed cross moments. Gain uses a scalar per pair. The low-rank programmer computes the pseudoinverse regression residual and truncates its SVD. Delta writes normalized online residuals. Writes include shared projection. Reads require only the serialized projection, state and query inputs. Timings cover 32 sessions. The hash covers that batch, while model and state bytes are serialized per session. MACs cover query products.

Run OPENBLAS_NUM_THREADS=1 PYTHONPATH=source python source/bench.py development then fresh.

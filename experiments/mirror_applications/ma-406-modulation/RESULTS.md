# MA-406
H Context input modulation and column normalization reduce aligned soft NLL by .003 vs IA3, FiLM and unnormalized modulation, within .01 of private heads at <=40% private bytes. Context collapse costs .01.
T [406011, 406012, 406013]. NLL normalized 1.876958, input 1.877794, FiLM 1.912374, private 1.870917. Collapse cost 0.09643. 1024 vs private 3200 B. Means (aligned NLL, stress NLL, best constant role NLL, bytes, ms per 3072) {'film': (1.9123745, 1.9615847, 1.9534821, 1664, 1.2445683), 'ia3': (1.9120328, 1.9611377, 1.9518152, 1152, 1.6100963), 'input': (1.8777941, 1.9893936, 1.9733653, 1024, 1.152243), 'mirror': (1.8769581, 1.9888825, 1.9733878, 1024, 1.24679), 'private': (1.8709166, 1.870676, 1.9763403, 3200, 1.1383457), 'tied': (1.9390343, 2.0354596, 1.9390343, 896, 1.0306543)}.
D NOT ESTABLISHED on CPU.
C The aligned teacher explicitly normalizes projected columns. Supplied context avoids routing error.
U Learned context and language modeling.

# Routed INT4 experts
Run PYTHONPATH=source python -m unittest discover -s tests then python source/quant.py development and python source/quant.py fresh with NumPy and one BLAS thread.
Offloading work (arXiv 2312.17238) motivates accounting for stored inactive experts. Here all matrices decode on CPU, with top-one grouped execution. No transfer benchmark. MACs cover router and selected dense products. Row signs commute with hidden gating after ReLU. See protocol for generation.

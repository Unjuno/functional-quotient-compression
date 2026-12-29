# MA-102 temperature SiLU
Run PYTHONPATH=source python -m unittest discover -s tests and python source/ffn.py development then fresh with CPU PyTorch, one thread.
The learned inverse temperature s is positive. Multiplying u by sigmoid(su) equals SiLU(su)/s. Both implementations start from s=1 and pay for each log scale. A unit test checks equality within floating point tolerance. The negative teacher has independent up projections. All down weights are supplied and paid. Dense MACs exclude elementwise functions included in latency. Timing averages 40 batches of 512 inputs across four roles.

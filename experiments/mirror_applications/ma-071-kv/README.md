# MA-071 signed centroid views
Run PYTHONPATH=source python -m unittest discover -s tests and python source/cache.py development then fresh with NumPy, SciPy and one BLAS thread.
For every sequence, K/V and bank, store 16 floats and 64 nibbles. Ordinary VQ uses four centers, signed VQ also uses their negatives, product VQ independently selects two 2D halves. Nibbles waste two bits for ordinary VQ and one for signed VQ. This comparison only establishes the nibble layout. The 128-byte cache header specifies mode and dimensions.
MHA duplicates the GQA teacher, MQA averages it. Prep includes centroid fitting, decode includes gather and score. MACs count dense decode products only. No training updates or measured hardware traffic.

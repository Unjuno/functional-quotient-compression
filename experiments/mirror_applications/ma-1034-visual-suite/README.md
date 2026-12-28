# MA-1034 — classification and temporal memory placement

Use MA-1032 environment and assets, add ../ma-1032-bridge/source to PYTHONPATH, install pyarrow. SAM2 runs at 256 pixels as in MA-1032. Download to /dev/shm/vision and check runs/assets.sha256.

* davis.zip from https://data.vision.ee.ethz.ch/csergi/share/davis/DAVIS-2017-trainval-480p.zip
* cifar.parquet from https://huggingface.co/datasets/uoft-cs/cifar10/resolve/main/plain_text/test-00000-of-00001.parquet
* vocab.json and merges.txt from https://huggingface.co/openai/clip-vit-base-patch32/resolve/main/

Run python -m unittest discover -s tests and python source/suite.py development then fresh. For each task use development selection in FREEZE.md. A fixed normalized sum and difference across channel halves is its own inverse. Charge scales, headers and packed values using torch.save. Model bytes from MA-1032 manifest accounting. Text prototypes already materialized so tokenizer is fit-only. Archive includes all retained object outputs. Decode immediately after packing, check serialized roundtrip separately. No runtime RAM savings implied. Measured wall includes scoring and verification, excludes common preparation (prep_s), model loading and fit-only assets. Selector timing is a sum of measured arm components. Benchmark proxies inspired by PA313–315 and PA317, no published adapter training replication. Current test images may overlap historical screens. Novel means no image examples in prototype fitting.
Run python source/report.py after each stage to freeze selection or write aggregate CSV. Archive hash covers video only.

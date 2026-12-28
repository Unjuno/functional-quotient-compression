# MA-776 · Invertible latent steering on Pythia

PA201, PA96 and PA97. Frozen EleutherAI/pythia-70m at a39f36b100fe8a5377810d56c3f4789b9c53ac42. Use Transformers 4.57.1, CPU PyTorch, tokenizers and safetensors. The sibling source reads three files only. Use an empty model directory.

    mkdir -p model
    for f in config.json tokenizer.json model.safetensors; do
      curl -fsSL https://huggingface.co/EleutherAI/pythia-70m/resolve/a39f36b100fe8a5377810d56c3f4789b9c53ac42/$f -o model/$f
    done
    manifest=$PWD/sources.sha256
    (cd model && sha256sum -c "$manifest")
    export PYTHONPATH=source OPENBLAS_NUM_THREADS=1
    python -m unittest discover -s tests
    python source/chart.py development extract
    python source/chart.py fresh extract
    python source/diagnose.py

Read the final normalized state at the last non-padding token. The target is the same comparison with a directive to respond yes, no, true or false. An unrelated arithmetic completion uses the same operands. Two alternating additive couplings with width-eight tanh networks define an invertible chart. Translate in chart space then invert. Independent fits one mapper per directive. Mean uses unregularized mean difference. Affine learns a bias and rank-four correction. Both charts and affine use paired regression with an off-target penalty.

Count actual frozen inference files, adapter weights and header. Hidden-state caches are training data. Timing and MACs cover intervention only after loading, with four directions processed together. The diagnostic reruns frozen fits, checking forward hidden saturation and relative variation of shifts.

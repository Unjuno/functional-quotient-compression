# MA-1109 | Compositional prompt generation

Use the CPU PyTorch and scikit-learn environment from MA-1098.

```bash
export PYTHONPATH=source:../ma-1098-base-spectrum/source OPENBLAS_NUM_THREADS=1
python source/textgen.py development
python -m unittest discover -s tests
```

For fresh replay run `python source/textgen.py fresh` before the tests. UCI optical recognition of handwritten digits. Parity MLP with second-layer adaptation. The prompt "detect digit two or three" requests a binary classifier for a union. A template parser selects the two word embeddings. Their mean feeds the generator. Only combinations are new, all names appear in training. Both images and pair identities are disjoint across adaptation train and test. Parity pretraining sees 1257 training images. Test is 540 held images.

PA363 and PA368 motivate the rank-two generated factor control. Direct skips the hidden projection. FiLM scales and shifts the second preactivation. Dense and View learn the same size pair of bases and generate either an 8 by 8 matrix or eight signed gains. Wrong shifts both requested digits by three, keeping the trained View weights. Full payload includes vocabulary, embeddings, generator and base. Request bytes sum raw UTF-8 inputs. Mean generation time includes parsing and matrix construction for ten prompts, separately from warm scoring of 5400 prompt-image pairs. Each isolated forward uses 8256 linear MACs plus any modulation. The decoder costs 16 times output width MACs after a 192 MAC hidden projection, or 12 times output width for direct. Training uses 300 steps of 35 prompts times 64 images each. No external language encoder.

# MA-1151 · First-order ambisonic reflection field

PA412 motivates direction-conditioned first-order channels. A rectangular image-source simulator returns complex WXYZ with unit omnidirectional and Cartesian directional components. Only first reflections are present. Six wall amplitudes are hidden. Geometry, source and microphone coordinates are common external inputs. The shared neural readout uses a linear skip on WXYZ and six random sine/cosine pairs. Each path has spherical spreading and physical propagation phase. Complex residuals fit real ridge coefficients. Rank one truncates the full readout correction by SVD. Directional residual gains use a constant and XYZ. The wall controls use the same residual with one coefficient per wall, exploiting the known simulator structure.

    export PYTHONPATH=source OPENBLAS_NUM_THREADS=1
    python -m unittest discover -s tests
    python source/foa.py development
    python source/foa.py fresh

Each payload covers eight rooms including 7 header/seed bytes and 256 shared readout bytes. Runtime covers feature regeneration and prediction after reload over ten batches per room. Training solves include shared fit, rank one adds eight SVDs. Extra gain terms count path-bin-channel-feature combinations. They exclude the base readout and overhead. Metrics average room NMSE and target-power-weighted absolute wrapped phase errors. See FREEZE.md for the pre-fresh supplemental comparison.

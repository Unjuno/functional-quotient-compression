# MA-1145 | Cross-integrator balance screen

CPU PyTorch, MuJoCo 3.17.0 and NumPy. Run here

```bash
export PYTHONPATH=source
python source/balance.py development
python -m unittest discover -s tests
python source/balance.py fresh
```

A motorized hinge supports a bob. MuJoCo uses RK4. The independent semiimplicit implementation integrates the same equations. Test instantaneous acceleration agreement separately. Both engines use identical commands, disturbances, initial states and trained policy for each paired seed. Applied torque gets independent Gaussian perturbations at steps 30, 90 and 120. Motor gain drops at step 75 to a uniform value between .65 and .90.

Eight recent angle, angular velocity and requested torque observations condition all learned controllers. Only the latest angle and rate are required for fixed feedback. Explicit ID estimates normalized physics. Latent directly predicts two feedback gains. Contrast mixes the eight training gain profiles using prototype supervision. GRU replays the window each tick. View uses one latent and an affine decoder. Physical parameters are available for training labels only. The fixed header stores 128 bytes. MACs cover linear operations. State bytes count retained observation history. Time per policy call excludes simulator and history insertion. Engine rows share training cost.

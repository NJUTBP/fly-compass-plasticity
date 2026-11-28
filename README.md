# Movement-gated plasticity mitigates sampling-induced map distortion in a *Drosophila* compass model

Boyuan Li, Mengjiao Zuo, Wei Wang, and Feng Liu

Simulation code and precomputed results for the accompanying paper. The included data can be used to reproduce all six main figures and ten supplementary figures.

## Install

Use Python 3.11 or 3.12:

```bash
git clone https://github.com/NJUTBP/fly-compass-plasticity.git
cd fly-compass-plasticity
python -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements.txt
```

On Windows PowerShell, replace the activation command with `.venv\Scripts\Activate.ps1`.
Run all commands below from the repository root.

## Reproduce the paper figures

```bash
python plotting/run_all_figures.py --formats pdf png
```

This generates Figures 1–6 in `figures/`, Supplementary Figures 1–10 in `figures/si/`, and the underlying figure tables in `figures/source_data/`. This step uses the precomputed results in `data/` and requires no raw trajectory download.

Supplementary Figure 6 covers heading-reference perturbations; Supplementary Figure 7 compares movement-linked learning gates.

## Sign convention

Angular velocity `v` keeps the sign of the recorded series. `v > 0` denotes a clockwise (rightward) turn of the fly viewed from above. With P-EN units numbered from 1, positive `v` drives the even-numbered P-EN_R units (right protocerebral bridge) and moves both the landmark position and the E-PG bump toward larger preferred directions (counterclockwise on the rings in Fig. 1A). Negative `v` drives the odd-numbered P-EN_L units.

## Rerun simulations

To rerun simulations, obtain the walking recordings from [Haberkern et al. (2019)](https://github.com/jayaraman-lab/HaberkernEtAl2019-2D-VR-for-flies), under `Data/1Dvs2Dcomparison_4conditions/WTB/female/rawData/`.

Use trial 1 from flies **f06, f08, f14, f15, f18, f21, f23, and f25**. Save each 50-ms angular-velocity series as a one-dimensional NumPy array (float64, rad/s, 12,000 samples) in `data/trajectories/`, named `v_WTB_f06_1.npy`, etc. The loader handles interpolation and clipping.

For example, rerun the main map-formation comparison and its statistical analysis:

```bash
python experiments/map_formation.py run --suite confirm --scales 0.037037 --workers 4
python experiments/map_formation.py analyze --suite confirm
```

Results are written to `data/map_formation/confirm/`. Adjust `--workers` to the available CPU cores. Other experiments are in `experiments/`; use each script's `--help` to view its commands and settings.

## PEN-to-EPG pretraining

The reported simulations use the bundled PEN-to-EPG weight matrices and their corresponding speed calibrations. Independent pretraining starts from uniform weights of 0.05 and uses activity-dependent learning with a fixed visual map, alternating light and dark phases, and seeded Ornstein–Uhlenbeck angular velocity. The complete random input histories for the bundled matrices are unavailable.

```bash
python experiments/pretrain_pen.py --duration 2 --seed 0
python experiments/pretrain_pen.py --duration 5000 --seed 0 --out-dir outputs/pretraining/seed0
```

The default training duration is 5000 s. Each run saves `pen_weights.npy`, `weight_snapshots.npz`, and `metadata.json` in a new directory under `outputs/pretraining/` or at `--out-dir`. Pretraining runs without walking recordings.

To test and calibrate a newly trained matrix, supply it explicitly and choose a separate results directory.

```bash
python experiments/path_integration.py gain --variants orig_npy lin_x3_fast --weights outputs/pretraining/seed0/pen_weights.npy --out-dir outputs/pretraining/seed0/pi
python experiments/path_integration.py calibrate --variant lin_x3_fast --context dark --weights outputs/pretraining/seed0/pen_weights.npy --out-dir outputs/pretraining/seed0/pi
```

With custom weights, `orig_npy` uses the matrix directly and `lin_x3_fast` still applies rotation averaging followed by threefold scaling. For `behavior` replay, install the walking recordings, select the same variant and weight file, and pass the new dark calibration JSON printed by `calibrate` via `--calib`.

## Tests

Run the pretraining tests independently of the walking recordings with `python tests/test_pretraining.py`.

With the trajectory files in place:

```bash
python tests/run_all.py
```

## License

The code is released under the [MIT License](LICENSE).

# Movement-aligned plasticity reduces map distortion in a *Drosophila* compass model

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

## Rerun simulations

To rerun simulations, obtain the walking recordings from [Haberkern et al. (2019)](https://github.com/jayaraman-lab/HaberkernEtAl2019-2D-VR-for-flies), under `Data/1Dvs2Dcomparison_4conditions/WTB/female/rawData/`.

Use trial 1 from flies **f06, f08, f14, f15, f18, f21, f23, and f25**. Save each 50-ms angular-velocity series as a one-dimensional NumPy array (float64, rad/s, 12,000 samples) in `data/trajectories/`, named `v_WTB_f06_1.npy`, etc. The loader handles interpolation and clipping.

For example, rerun the main map-formation comparison and its statistical analysis:

```bash
python experiments/map_formation.py run --suite confirm --scales 0.037037 --workers 4
python experiments/map_formation.py analyze --suite confirm
```

Results are written to `data/map_formation/confirm/`. Adjust `--workers` to the available CPU cores. Other experiments are in `experiments/`; use each script's `--help` to view its commands and settings.

## Tests

With the trajectory files in place:

```bash
python tests/run_all.py
```

## License

The code is released under the [MIT License](LICENSE).

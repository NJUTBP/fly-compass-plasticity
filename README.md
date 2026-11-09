# Movement-aligned plasticity reduces map distortion in a *Drosophila* compass model

Code and precomputed analysis outputs accompanying the manuscript:

> **Movement-aligned plasticity reduces map distortion in a *Drosophila* compass model**  
> Boyuan Li, Mengjiao Zuo, Wei Wang, and Feng Liu

This repository contains:
1. **Model and statistical analysis package (`hdx/`)**: Ring-attractor compass dynamics, path-integration (PEN) calibration, movement-linked plasticity gates, learning-target manipulations, and paired statistical tests.
2. **Simulation and analysis scripts (`experiments/`)**: Entry points for path-integration calibration, de novo map formation, dwell-geometry analysis, mechanistic controls, cue-validity timing, and established-map maintenance.
3. **Figure generation (`plotting/`)**: Standalone scripts that generate **Figures 1–6** and **Supplementary Figures 1–10** (plus `figures/source_data/*.csv`) directly from the precomputed results in `data/`.
4. **Precomputed results and initial weights (`data/`)**: Unpacked summary tables (`.csv`), calibration/template tables (`.json`), illustrative single-run traces (`.npz`), and initial PEN-to-EPG synaptic weight matrices (`data/weights/`).

## 1. Environment Setup

Python 3.11 or 3.12 is recommended:

```bash
python -m venv .venv
source .venv/bin/activate        # On Windows: .venv\Scripts\activate
pip install -r requirements.txt
```

- **Plotting** uses `numpy`, `scipy`, `pandas`, `matplotlib`, `Pillow`, and `PyMuPDF` (to embed the vector schematics `plotting/assets/Fig1A.pdf` and `Fig4A.pdf`).
- **Numerical simulations** additionally use `numba` to JIT-compile the two-stage Heun integration kernels (`hdx/kernel.py` and `hdx/kernel_tf.py`). If `numba` is not installed or `HDX_NO_NUMBA=1` is set, the code automatically falls back to pure Python with identical numerical results.

## 2. Repository Structure

```text
fly-compass-plasticity/
├── README.md
├── requirements.txt
├── .gitignore
├── hdx/                              # Core model, numerical integration, plasticity gates, and statistics
│   ├── params.py                     # Model constants and parameter vectors (Table 1)
│   ├── inputs.py                     # Behavioral angular-velocity loader and dopamine kinetics D(t)
│   ├── weights.py                    # Ring-attractor recurrent, visual R->EPG, and PEN->EPG weights
│   ├── pi.py                         # PEN path-integration variants and inverse velocity calibration
│   ├── kernel.py                     # Two-stage Heun integration kernel (EPG, PEN, plastic R->EPG)
│   ├── kernel_tf.py                  # Learning-target manipulation kernel (teacher/phase forcing)
│   ├── sim.py                        # Simulation wrapper and initial bump construction
│   ├── signals.py                    # Plasticity gating rules and Eq. (6) opportunity budget matching
│   ├── gates.py                      # Heading-wise allocation, bin-shuffled, shape-family, and opto gates
│   ├── probes.py                     # Frozen-weight landmark probes, weight-decoded map metrics, dark replay
│   ├── template.py                   # Phase-aligned EPG bump templates for teacher/phase forcing
│   ├── trajectories.py               # Trajectory spike detection, clipping variants, and occupancy metrics
│   ├── stats.py                      # Fly-paired bootstrap CIs, t-tests, Wilcoxon, sign-flip, and Holm step-down
│   ├── stats_ext.py                  # Paired TOST equivalence, cluster bootstrap slopes, exact Spearman
│   ├── jit.py                        # Optional Numba JIT decorator with pure-Python fallback
│   └── runner.py                     # Parallel job execution and result collection
├── experiments/                      # Simulation and statistical analysis entry points
│   ├── path_integration.py           # PEN pathway gain audit, calibration, and 20-s dark replay
│   ├── pi_comparison.py              # De novo map formation under baseline vs. calibrated PI
│   ├── map_formation.py              # Main formation suites (frontier, confirm, alloc, kinetics, pinoise)
│   ├── dwell_geometry.py             # First-order dwell-induced map compression analysis
│   ├── mechanistic_controls.py       # Heading-wise allocation, TF/PF target manipulations, gate shapes, spikes, opto
│   ├── mechanistic_analysis.py       # Statistical analysis and family-wise evaluation for mechanistic controls
│   ├── trajectory_stats.py           # Trajectory input statistics and across-fly dose-response analysis
│   ├── cue_timing.py                 # Cue-validity timing and motion-blur assays
│   ├── map_maintenance.py            # Established-map maintenance under visual and weight noise
│   └── fig_examples.py               # Example runs and signals for illustration panels
├── plotting/                         # Figure generation (reads precomputed outputs in data/; runs no simulations)
│   ├── run_all_figures.py            # Unified entry point for Figures 1-6 and Supplementary Figures 1-10
│   ├── plot_figure01.py..06.py       # Scripts for Main Figures 1-6
│   ├── plot_supplementary01.py..10.py # Scripts for Supplementary Figures 1-10
│   ├── sources.py                    # Data loaders for main and assay outputs in data/
│   ├── supp_sources.py               # Data loaders for data/mechanistic_controls/
│   ├── figstyle.py                   # Shared typography, color palette, and layout checks
│   ├── si_style.py                   # Supplementary figure style settings
│   ├── pdf_panels.py                 # Vector PDF panel composition for Fig1A and Fig4A
│   └── assets/                       # Vector schematics (Fig1A.pdf, Fig4A.pdf)
├── data/                             # Unified directory of initial weights and precomputed results
│   ├── weights/                      # Initial PEN->EPG weight matrices (W_hrhd_0.npy, W_hrd_0_new.mat)
│   ├── examples/                     # Illustrative trajectory signals, dark replay, and 600-s formation snapshots
│   ├── path_integration/             # PEN velocity-calibration lookup JSONs and dark-replay summaries
│   ├── pi_comparison/                # Baseline vs. calibrated PI map-formation summaries
│   ├── map_formation/                # Main formation suite summaries (frontier, frontier_lowrate, confirm, alloc, kinetics, pinoise)
│   ├── dwell_geometry/               # Dwell-geometry analysis tables and example residuals
│   ├── mechanistic_controls/         # Heading allocation, target manipulation, gate shape, spike, DA, and opto tables
│   ├── cue_timing/                   # Cue-timing assay summaries (main and acquired-map settings)
│   └── map_maintenance/              # Established-map maintenance per-seed summary table
└── tests/                            # Unit and regression tests
```

## 3. Reproducing Figures from Precomputed Results

All 16 figures (**Figures 1–6** and **Supplementary Figures 1–10**) and their companion source-data tables can be generated directly from `data/` without re-running simulations or downloading raw behavioral recordings:

```bash
# Check that all required precomputed input files in data/ are present
python plotting/run_all_figures.py --check

# Generate all 16 figures (PDF and PNG) and export figures/source_data/*_source_data.csv
python plotting/run_all_figures.py --formats pdf png

# Generate specific figures only (e.g., Main Figures 1-6)
python plotting/run_all_figures.py --only 1 2 3 4 5 6 --formats pdf png
```

### Figure-to-Script and Data Mapping

| Figure | Script | Precomputed Data Inputs (`data/`) |
|---|---|---|
| **Figure 1** | `plotting/plot_figure01.py` | `plotting/assets/Fig1A.pdf`, `examples/pi_replay_example.npz`, `examples/fig1_example_run.npz`, `examples/example_signals.npz` |
| **Figure 2** | `plotting/plot_figure02.py` | `examples/example_signals.npz`, `map_formation/frontier_lowrate/`, `map_formation/confirm/` |
| **Figure 3** | `plotting/plot_figure03.py` | `examples/example_signals.npz`, `map_formation/alloc/`, `map_formation/confirm/` |
| **Figure 4** | `plotting/plot_figure04.py` | `plotting/assets/Fig4A.pdf`, `dwell_geometry/example_local.npz`, `mechanistic_controls/heading_allocation/fly_level.csv` |
| **Figure 5** | `plotting/plot_figure05.py` | `mechanistic_controls/heading_allocation/fly_level.csv`, `mechanistic_controls/target_manipulation/fly_level.csv` |
| **Figure 6** | `plotting/plot_figure06.py` | `examples/example_signals.npz`, `map_formation/kinetics/` |
| **Supp. Fig. 1** | `plotting/plot_supplementary01.py` | `path_integration/` (`calib_lin_x3_fast_*.json`, `gain_summary.csv`, `behavior_summary.csv`) |
| **Supp. Fig. 2** | `plotting/plot_supplementary02.py` | `pi_comparison/calibrated/`, `pi_comparison/baseline/` |
| **Supp. Fig. 3** | `plotting/plot_supplementary03.py` | `map_formation/frontier_lowrate/`, `map_formation/frontier/` |
| **Supp. Fig. 4** | `plotting/plot_supplementary04.py` | `mechanistic_controls/trajectory_stats/`, `mechanistic_controls/spike_controls/`, `mechanistic_controls/virtual_interventions/`, `map_formation/confirm/`, `map_formation/alloc/` |
| **Supp. Fig. 5** | `plotting/plot_supplementary05.py` | `mechanistic_controls/heading_allocation/fly_level.csv`, `mechanistic_controls/target_manipulation/fly_level.csv` |
| **Supp. Fig. 6** | `plotting/plot_supplementary06.py` | `map_formation/kinetics/`, `mechanistic_controls/gate_shapes/`, `mechanistic_controls/da_sensitivity/` |
| **Supp. Fig. 7** | `plotting/plot_supplementary07.py` | `examples/example_signals.npz`, `map_formation/pinoise/` |
| **Supp. Fig. 8** | `plotting/plot_supplementary08.py` | `examples/example_signals.npz`, `cue_timing/main/`, `cue_timing/acquired/`, `map_maintenance/summary.csv` |
| **Supp. Fig. 9** | `plotting/plot_supplementary09.py` | `cue_timing/main/`, `cue_timing/acquired/` |
| **Supp. Fig. 10** | `plotting/plot_supplementary10.py` | `map_maintenance/summary.csv` |

## 4. Behavioral Trajectory Data Acquisition and Preprocessing

The 8 walking angular-velocity trajectories analyzed in this study are third-party behavioral recordings from **Haberkern et al. (2019)** and are not directly redistributed in this repository:

- **Original study citation**: H. Haberkern, M. A. Basnak, B. Ahanonu, D. Schauder, J. D. Cohen, M. Bolstad, C. Bruns, and V. Jayaraman, "Visually guided behavior and optogenetically induced learning in head-fixed flies exploring a virtual landscape," *Current Biology* **29**, 1647–1659.e8 (2019). Paper DOI: [https://doi.org/10.1016/j.cub.2019.04.033](https://doi.org/10.1016/j.cub.2019.04.033)
- **Original authors' GitHub data repository**: [https://github.com/jayaraman-lab/HaberkernEtAl2019-2D-VR-for-flies](https://github.com/jayaraman-lab/HaberkernEtAl2019-2D-VR-for-flies) (under `Data/1Dvs2Dcomparison_4conditions/WTB/female/rawData/`)

### Which workflows require the behavioral trajectories?

- **No behavioral trajectory files needed**:
  - Regenerating all 16 manuscript and supplementary figures (`python plotting/run_all_figures.py`).
  - Re-computing established-map maintenance paired statistics from the precomputed seed table (`python experiments/map_maintenance.py analyze`).
- **Behavioral trajectory files required**:
  - Re-running numerical network simulations (`experiments/path_integration.py`, `pi_comparison.py`, `map_formation.py`, `dwell_geometry.py`, `mechanistic_controls.py`, `cue_timing.py`, `map_maintenance.py run`, `fig_examples.py`).
  - Running trajectory input inventory/dose-response (`experiments/trajectory_stats.py`) and the unit test suite (`tests/run_all.py`).

### Preprocessing and file placement

1. Obtain the 8 wild-type Berlin (WTB) female recordings (`f06`, `f08`, `f14`, `f15`, `f18`, `f21`, `f23`, `f25`, trial 1; ~600 s each, sampled at `50 ms` = 12,000 samples) from `Data/1Dvs2Dcomparison_4conditions/WTB/female/rawData/` in the repository above.
2. Save each fly's `50 ms` rotational velocity series (in `rad/s`, 1D `float64` NumPy array of length `12000`) into `data/trajectories/` (or a custom directory specified via `HDX_TRAJ_DIR=/path/to/dir`) with the filenames:
   - `v_WTB_f06_1.npy`, `v_WTB_f08_1.npy`, `v_WTB_f14_1.npy`, `v_WTB_f15_1.npy`, `v_WTB_f18_1.npy`, `v_WTB_f21_1.npy`, `v_WTB_f23_1.npy`, `v_WTB_f25_1.npy`
3. When loaded by `hdx.inputs.fly_velocity(fly)`, each `rad/s` series is converted to `deg/s`, linearly interpolated from `50 ms` to the integration step `dt = 0.2 ms`, rounded to `0.01 deg/s`, and clipped to `±600 deg/s` (Supplementary Methods S1).

## 5. Running Simulations and Statistical Analyses

Once the 8 trajectory `.npy` files are placed in `data/trajectories/`, all simulation and analysis workflows can be executed from the repository root (adjust `--workers` to match available CPU cores):

```bash
# 1. Path-integration gain audit, velocity calibration, and 20-s dark replay (Fig. 1B, Supp. Fig. 1)
python experiments/path_integration.py gain --workers 12
python experiments/path_integration.py calibrate --variant lin_x3_fast --context uniform:0.25 --workers 12
python experiments/path_integration.py calibrate --variant lin_x3_fast --context dark --workers 12
python experiments/path_integration.py behavior --workers 12
python experiments/path_integration.py behavior --variants lin_x3_fast --calib data/path_integration/calib_lin_x3_fast_dark.json --workers 12
python experiments/path_integration.py analyze

# 2. De novo map formation under calibrated vs. baseline PI (Supp. Fig. 2)
python experiments/pi_comparison.py run --pi lin_x3_fast --calib data/path_integration/calib_lin_x3_fast_uniform0.25.json --tag calibrated --workers 12
python experiments/pi_comparison.py analyze --tag calibrated
python experiments/pi_comparison.py run --pi orig_npy --tag baseline --workers 12
python experiments/pi_comparison.py analyze --tag baseline

# 3. Main map-formation suites: learning-rate scans, confirmatory, R-unit allocation, gate kinetics, PI perturbation (Figs. 2, 3, 6; Supp. Figs. 3, 6, 7)
python experiments/map_formation.py run --suite frontier --workers 12
python experiments/map_formation.py analyze --suite frontier
python experiments/map_formation.py run --suite frontier --scales 0.004115 0.012346 0.018519 0.024691 0.037037 0.055556 --tag lowrate --workers 12
python experiments/map_formation.py analyze --suite frontier --tag lowrate

python experiments/map_formation.py run --suite confirm --scales 0.037037 --workers 12
python experiments/map_formation.py analyze --suite confirm
python experiments/map_formation.py run --suite alloc --scales 0.037037 --workers 12
python experiments/map_formation.py analyze --suite alloc
python experiments/map_formation.py run --suite kinetics --scales 0.037037 --workers 12
python experiments/map_formation.py analyze --suite kinetics

python experiments/map_formation.py noisecal --workers 12
python experiments/map_formation.py run --suite pinoise --scales 0.037037 --workers 12
python experiments/map_formation.py analyze --suite pinoise

# 4. Dwell-induced map compression analysis (Fig. 4B)
python experiments/dwell_geometry.py predict
python experiments/dwell_geometry.py analyze --runs data/map_formation/alloc --tag local

# 5. Mechanistic controls and robustness suites (Figs. 4C-E, 5; Supp. Figs. 4, 5, 6; Supp. Tables 2-4)
python experiments/mechanistic_controls.py run --suite a1 --workers 12
python experiments/mechanistic_analysis.py a1

python experiments/mechanistic_controls.py template
python experiments/mechanistic_controls.py run --suite a2tf --workers 12
python experiments/mechanistic_controls.py run --suite a2pf --workers 12
python experiments/mechanistic_controls.py run --suite a2ref --workers 12
python experiments/mechanistic_controls.py run --suite a2tfemp --workers 12
python experiments/mechanistic_analysis.py a2

python experiments/mechanistic_controls.py run --suite a3 --workers 12
python experiments/mechanistic_controls.py run --suite a5 --workers 12
python experiments/mechanistic_controls.py run --suite a5clip --workers 12
python experiments/mechanistic_controls.py run --suite a6 --workers 12
python experiments/mechanistic_controls.py run --suite a7 --workers 12
python experiments/mechanistic_analysis.py a3
python experiments/mechanistic_analysis.py a5
python experiments/mechanistic_analysis.py a6
python experiments/mechanistic_analysis.py a7

python experiments/trajectory_stats.py inventory
python experiments/trajectory_stats.py doseresp

# 6. Cue-validity timing and established-map maintenance (Supp. Figs. 8-10)
python experiments/cue_timing.py run --tag main --workers 12
python experiments/cue_timing.py analyze --tag main
python experiments/cue_timing.py run --init acquired --map-gate --regimes high_valid low_valid --tag acquired --workers 12
python experiments/cue_timing.py analyze --tag acquired

python experiments/map_maintenance.py run --workers 10
python experiments/map_maintenance.py analyze
```

## 6. Running Unit Tests

With the 8 behavioral trajectory `.npy` files placed in `data/trajectories/`, run the test suite via:

```bash
python tests/run_all.py          # Full test suite
python tests/run_all.py --fast   # Fast subset (skips multi-second network integration tests)
```

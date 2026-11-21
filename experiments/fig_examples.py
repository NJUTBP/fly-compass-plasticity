"""Example trajectories and model states for the illustration panels (Fig. 1 B-E; SI Fig. 2D-E; panel A of Figs 2, 3, 6).

Nothing here changes the model, the learning rules, the parameters or any reported group statistic.  Every
quantity is produced by the official experiment code paths on one recorded trajectory chosen a priori:
fly f06, formation start 0 s (the first trajectory and start of the dataset), preprocessed with the
prespecified despiking filter (`traj='ds'` in hdx/trajectories.py; Supplementary Methods S4 and Supplementary
Fig. 4C) to interpolate isolated two-sample ball-tracking spike reversals (0.08% of samples, e.g. at 4.9 s).
The recording-only `record_E` switch and `record_window_states` helper of hdx/kernel.py leave every
dynamical state bit-identical.

Subcommands (run from the project root; numba recommended):
  python experiments/fig_examples.py replay      # 32 dark replays x {baseline, calibrated}; picks example window
  python experiments/fig_examples.py run         # one 600-s DAk10 formation run (despiked f06) with internal states
  python experiments/fig_examples.py signals     # learning-rate signals, D(t), PI perturbations, channel allocation
  python experiments/fig_examples.py pack        # write data/examples/*.npz|csv
  python experiments/fig_examples.py dynamics30  # compute/append 0-30 s P_i, g_j, W_ij traces into fig1_example_run.npz
"""
import argparse
import json
import time
from pathlib import Path

import _common  # noqa: F401  (paths, single thread)
import numpy as np
import pandas as pd

import map_formation as P4
from hdx import DATA_DIR, inputs
from hdx import pi as PI
from hdx import trajectories as TR
from hdx.kernel import record_window_states
from hdx.params import BIN, CUE, DT, MOTOR
from hdx.probes import frozen_probe, local_gain, pi_trial, probe_metrics, wrap_deg
from hdx.signals import bin_means, build_rate, presyn_gate, speedup_needed
from hdx.sim import _wrec, bump_init, cue_path, run
from hdx.weights import W_vis_init

ROOT = Path(__file__).resolve().parents[1]
RAW = DATA_DIR / 'examples' / 'runs'
OUT = ROOT / 'data' / 'examples'
FLY, START = 'f06', 0.0
TRAJ = 'ds'                           # prespecified despiking filter (hdx/trajectories.py) removes tracking spikes
SCALE = 0.037037                      # = --scales 0.037037 of the confirm/alloc/kinetics/pinoise suites
CAL_DARK = 'data/path_integration/calib_lin_x3_fast_dark.json'
E_WINDOWS = [(0.0, 60.0), (540.0, 600.0)]   # stored EPG-state windows (s), 10-ms resolution, float32
DYN_WIN_S = 30.0                             # initial 30-s window recorded for Supplementary Fig. 2D-E
# Representative synapses for RU j = 64 (0-based 63, preferred angle 0 deg):
# E-PG i = 64 (0 deg, coactive), i = 10 (56.25 deg, bump flank), i = 32 (180 deg, opposite)
W_SAMPLE_J = 63
W_SAMPLE_IS = np.array([63, 9, 31], dtype=np.int64)
W_SAMPLE_THETA_I_DEG = np.array([0.0, 56.25, 180.0], dtype=np.float64)


def confirm_job(rule='DA_k10', save_E=True, suite='confirm', max_s=600.0, tile=2, probe_times=None, noise='clean',
                fly=FLY, start=START, save_snaps=True, traj=TRAJ):
    return dict(name=f"{fly}_s{int(start)}_{rule}_e{P4.fmt_scale(SCALE)}_{noise}_{traj}", suite=suite, fly=fly,
                start_s=float(start), rule=rule, eta_scale=SCALE, noise=noise, pi='lin_x3_fast', calib=P4.CALIB,
                init='uniform', w0=0.25, tile=tile, max_s=max_s, schedule='light', light_s=40.0, dark_s=20.0,
                pin_tau=0.5, snap_s=10.0, probe_times=list(probe_times or P4.PT_LONG), save_snaps=save_snaps,
                formation_threshold_deg=10.0, save_E=save_E, traj=traj, **P4.parse_noise(noise))


def protocol_inputs(job):
    """Input construction matching map_formation.job_form and mechanistic_controls.py (supporting traj='ds'|'orig')."""
    v_full = TR.velocity_variant(job['fly'], job.get('traj', TRAJ))
    if job['tile'] > 1:
        v_full = np.tile(v_full, job['tile'])
    s0 = int(round(job['start_s'] / DT)) % len(v_full)
    v_roll = np.roll(v_full, -s0)
    T = len(v_full) if job['max_s'] <= 0 else min(len(v_full), int(round(job['max_s'] / DT)))
    v = np.ascontiguousarray(v_roll[:T])
    burn = np.ascontiguousarray(v_roll[-int(30 / DT):])
    nb = -(-T // BIN)
    da = inputs.dopamine(v, burn_in=burn) / 2.1 * job['eta_scale']
    mu = cue_path(v)
    vis = P4.schedule(nb, job)
    pre = presyn_gate(_common.cue_activity(mu[_common.bin_end_index(T)], vis))
    opp = pre.sum(axis=1)
    return dict(v=v, burn=burn, T=T, nb=nb, da=da, mu=mu, vis=vis, pre=pre, opp=opp)


def rate(rule, x, scale=SCALE):
    da_alt = {}
    key = speedup_needed(rule)
    if key is not None:
        da_alt[key] = inputs.dopamine(x['v'], burn_in=x['burn'], speedup=float(key)) / 2.1 * scale
    return build_rate(rule, x['da'], x['v'], x['opp'], da_alt=da_alt, v_burn=x['burn'])


def compute_window_dynamics(job, duration_s=DYN_WIN_S):
    """Compute 10-ms internal states (P_i, g_j, and representative W_ij) over [0, duration_s]."""
    x = protocol_inputs(job)
    eta, _ = rate(job['rule'], x, scale=job['eta_scale'])
    cfg = PI.get(job['pi'], str(ROOT / job['calib']))
    T_win = int(round(duration_s / DT)) + 1   # +1 so (T_win - 1) // BIN = 3000 samples (0.01 .. 30.00 s)
    v_win = np.ascontiguousarray(x['v'][:T_win], dtype=float)
    eta_win = np.ascontiguousarray(eta[:T_win], dtype=float)
    mu_win = np.ascontiguousarray(x['mu'][:T_win], dtype=float)
    vis_win = np.ascontiguousarray(x['vis'][:(T_win // BIN + 1)], dtype=float)
    vm_win = PI.motor_command(v_win, cfg['calib'])
    fidx = inputs.FLIES.index(job['fly'])
    W0 = W_vis_init(job['init'], w0=job['w0'], seed=100 * fidx + int(job['start_s']) % 97)
    E0 = bump_init(center_rad=mu_win[0])
    P0 = np.full(64, 0.1)
    E_rec, P_rec, g_rec, W_rec = record_window_states(
        vm_win, eta_win, mu_win, vis_win, np.ascontiguousarray(W0, dtype=float),
        _wrec(64), np.ascontiguousarray(cfg['Wpen'], dtype=float), 1.0, int(CUE['single']), 1,
        np.ascontiguousarray(cfg['prm'], dtype=float), int(MOTOR[cfg['motor']]),
        int(BIN), int(BIN), E0, P0, int(W_SAMPLE_J), W_SAMPLE_IS
    )
    return dict(
        E_check=E_rec.astype(np.float32),
        P_win0=P_rec.astype(np.float32),
        g_win0=g_rec.astype(np.float32),
        W_sample_win0=W_rec.astype(np.float32),
        W_sample_ru_deg=np.float64(0.0),
        W_sample_epg_deg=W_SAMPLE_THETA_I_DEG,
    )


def _run_formation_job(job, out_dir):
    """Run one formation trajectory (identical to map_formation.job_form, using job['traj'] via protocol_inputs)."""
    fly = job['fly']
    fidx = inputs.FLIES.index(fly)
    cfg = PI.get(job['pi'], str(ROOT / job['calib']) if job['calib'] else None)
    x = protocol_inputs(job)
    eta, _ = rate(job['rule'], x, scale=job['eta_scale'])
    W0 = W_vis_init(job['init'], w0=job['w0'], seed=100 * fidx + int(job['start_s']) % 97)
    prm = cfg['prm'].copy()
    v_motor, _ = P4.motor_with_noise(x['v'], cfg, job, fidx)
    labels = _common.speed_labels(x['v'], (10, 60))
    snap_every = int(round(job['snap_s'] / DT))
    r = run(x['v'], eta, WB0=W0, muB=x['mu'], visB=x['vis'], Wpen=cfg['Wpen'], motor=cfg['motor'], prm=prm,
            v_motor=v_motor, labels=labels, n_labels=3, snap_every=snap_every,
            E0=bump_init(center_rad=x['mu'][0]), record_E=bool(job.get('save_E', False)))
    snaps = r['snaps']
    cues_f, resp_f, _ = frozen_probe(r['WB'], Wpen=cfg['Wpen'], motor=cfg['motor'], prm=cfg['prm'])
    pm_final = probe_metrics(cues_f, resp_f)
    probes = {}
    for pt in job['probe_times']:
        if pt >= x['T'] * DT - 1e-9:
            probes[int(round(x['T'] * DT))] = (cues_f, resp_f, pm_final['rmse_free'])
            continue
        k = min(int(round(pt / job['snap_s'])), len(snaps) - 1)
        cues, resp, _ = frozen_probe(snaps[k], Wpen=cfg['Wpen'], motor=cfg['motor'], prm=cfg['prm'])
        probes[int(round(k * job['snap_s']))] = (cues, resp, probe_metrics(cues, resp)['rmse_free'])
    steps = r['rec_steps']
    save = dict(
        rec_steps=steps,
        phase_10ms=r['phase'].astype(np.float32),
        heading_10ms=x['mu'][steps - 1].astype(np.float32),
        eta_10ms=bin_means(eta).astype(np.float32),
        v_10ms=bin_means(x['v']).astype(np.float32),
        snaps=snaps.astype(np.float32),
        W_final=r['WB'],
        E_rec=r['E_rec'].astype(np.float32),
    )
    np.savez_compressed(out_dir / f"{job['name']}.npz", **save)
    late = [val[2] for t, val in probes.items() if t >= 120]
    row = dict(name=job['name'], fly=fly, start_s=job['start_s'], rule=job['rule'], traj=job.get('traj', TRAJ),
               eta_scale=job['eta_scale'], probe_rmse_late=float(np.mean(late)),
               **{f'probe_rmse_t{t}': float(val[2]) for t, val in probes.items()})
    return row, probes


# ------------------------------------------------------------------ path-integration replays (P0-1 protocol)
def cmd_replay(_):
    RAW.mkdir(parents=True, exist_ok=True)
    conds = {'baseline': (PI.get('orig_npy'), None), 'calibrated': (None, CAL_DARK)}
    rows, traces = [], {}
    for name, (cfg0, calib) in conds.items():
        cfg = cfg0 if cfg0 is not None else PI.get('lin_x3_fast', calib)
        for fly in inputs.FLIES:
            v_full = inputs.fly_velocity(fly)
            win = int(round(20 / DT))
            for w, s0 in enumerate(inputs.window_starts(len(v_full), win, 4, skip_steps=int(5 / DT))):
                v = v_full[s0:s0 + win]
                vm = PI.motor_command(v, cfg['calib'])
                bump, true, _ = pi_trial(v, Wpen=cfg['Wpen'], motor=cfg['motor'], prm=cfg['prm'], start_deg=180.0,
                                         v_motor=vm)
                err = wrap_deg(bump - true)
                rows.append(dict(pathway=name, fly=fly, window=w, start_s=s0 * DT,
                                 rmse=float(np.sqrt(np.mean(err ** 2))), local_gain=local_gain(bump, true),
                                 abs_err_20s=float(abs(err[min(len(err) - 1, int(20 / 0.01) - 1)]))))
                traces[(name, fly, w)] = (bump.astype(np.float32), true.astype(np.float32))
        print(f'replay {name}: done')
    df = pd.DataFrame(rows)
    df.to_csv(RAW / 'pi_replay_windows.csv', index=False)
    cal = df[df.pathway == 'calibrated'].copy()
    med = float(np.median(cal.rmse))
    ex = cal.iloc[int(np.argmin(np.abs(cal.rmse.to_numpy() - med)))]
    key = (ex.fly, int(ex.window))
    b_cal, true = traces[('calibrated',) + key]
    b_base, true2 = traces[('baseline',) + key]
    assert np.array_equal(true, true2)
    np.savez_compressed(RAW / 'pi_replay_example.npz', t=np.arange(1, len(true) + 1) * 0.01, true=true,
                        bump_calibrated=b_cal, bump_baseline=b_base, fly=np.array(ex.fly), window=int(ex.window),
                        selection=np.array('calibrated window whose displacement RMSE is closest to the median of 32'),
                        rmse_calibrated=float(ex.rmse),
                        rmse_baseline=float(df[(df.pathway == 'baseline') & (df.fly == ex.fly)
                                               & (df.window == ex.window)].rmse.iloc[0]))
    print(f'example window: {key}, calibrated RMSE {ex.rmse:.2f} (median {med:.2f})')


# ------------------------------------------------------------------ one formation run with EPG & internal states
def cmd_run(a):
    d = RAW / 'run'
    d.mkdir(parents=True, exist_ok=True)
    job = confirm_job('DA_k10', save_E=True, traj=a.traj)
    t0 = time.time()
    row, probes = _run_formation_job(job, d)
    print(f"run {job['name']}: {time.time() - t0:.1f} s; late RMSE {row['probe_rmse_late']:.3f}")
    z = dict(np.load(d / f"{job['name']}.npz"))
    dyn = compute_window_dynamics(job)
    assert np.allclose(dyn['E_check'], z['E_rec'][:len(dyn['E_check'])], atol=1e-6)
    np.savez_compressed(d / 'window_dynamics_30s.npz', **{k: v for k, v in dyn.items() if k != 'E_check'})
    (d / f"{job['name']}_row.json").write_text(json.dumps(row, default=float, indent=1))
    times_sorted = sorted(probes)
    np.savez_compressed(d / 'probe_times.npz', times=np.array(times_sorted), cues=probes[times_sorted[0]][0],
                        resp=np.array([probes[t][1] for t in times_sorted]),
                        rmse_free_run=np.array([probes[t][2] for t in times_sorted]))
    print('probe RMSE (run):', [round(probes[t][2], 3) for t in times_sorted])


# ------------------------------------------------------------------ learning-rate signals and perturbations
def cmd_signals(a):
    RAW.mkdir(parents=True, exist_ok=True)
    out = {}
    x = protocol_inputs(confirm_job('fixed', traj=a.traj))          # 600-s confirm/alloc protocol
    for rule in ('fixed', 'DA_k10', 'vabs', 'DA'):
        eta, info = rate(rule, x)
        out[f'eta10ms_{rule}'] = bin_means(eta).astype(np.float32)
        out[f'eta_mean_{rule}'] = float(eta.mean())
    out['v10ms_600s'] = bin_means(x['v']).astype(np.float32)
    eta_src, _ = rate('DA_k10', x)
    occ = x['pre'].sum(axis=0)
    out['opp_channel_fixed'] = (float(rate('fixed', x)[0][0]) * occ)
    out['opp_channel_DA_k10'] = (bin_means(eta_src)[:, None] * x['pre']).sum(axis=0)
    eta_al, info_al, lg = P4.alloc_rate('alloc_DA_k10', x['da'], x['v'], x['burn'], x['pre'], x['opp'])
    out['opp_channel_alloc'] = info_al['scale'] * occ * lg[0]
    out['alloc_l1_relative_error'] = info_al['alloc_l1_relative_error']
    out['alloc_capped_frac'] = info_al['alloc_capped_frac']
    out['occupancy_channel'] = occ
    # 300-s protocol (kinetics / pinoise): physical learning-rate signals eta(t), D(t), PI perturbations
    job = confirm_job('fixed', suite='kinetics', max_s=300.0, tile=1, probe_times=P4.PT_SHORT, traj=a.traj)
    y = protocol_inputs(job)
    out['v10ms_300s'] = bin_means(y['v']).astype(np.float32)
    out['D10ms_k1'] = bin_means(inputs.dopamine(y['v'], burn_in=y['burn'], speedup=1.0)).astype(np.float32)
    out['D10ms_k10'] = bin_means(inputs.dopamine(y['v'], burn_in=y['burn'], speedup=10.0)).astype(np.float32)
    for rule in ('fixed', 'DA', 'DA_k10', 'vabs'):
        eta300, _ = rate(rule, y)
        out[f'eta10ms_300s_{rule}'] = bin_means(eta300).astype(np.float32)
        out[f'eta_mean_300s_{rule}'] = float(eta300.mean())
    cfg = PI.get('lin_x3_fast', str(ROOT / P4.CALIB))
    for noise in ('add20', 'mul0.6', 'gain0.7'):
        jn = confirm_job('fixed', suite='pinoise', max_s=300.0, tile=1, probe_times=P4.PT_SHORT, noise=noise, traj=a.traj)
        _, vc = P4.motor_with_noise(y['v'], cfg, jn, inputs.FLIES.index(FLY))
        out[f'vpert10ms_{noise}'] = bin_means(vc).astype(np.float32)
    np.savez_compressed(RAW / 'signals.npz', **{k: np.asarray(v) for k, v in out.items()})
    run_npz = RAW / 'run' / f"{confirm_job('DA_k10', traj=a.traj)['name']}.npz"
    if run_npz.exists():
        same = np.array_equal(np.load(run_npz)['eta_10ms'], out['eta10ms_DA_k10'])
        print(f'DAk10 eta (re-derived) identical to the formation run: {same}')
    print('saved signals.npz successfully')


# ------------------------------------------------------------------ package for plotting
def cmd_pack(a):
    OUT.mkdir(parents=True, exist_ok=True)
    job = confirm_job('DA_k10', traj=a.traj)
    z = np.load(RAW / 'run' / f"{job['name']}.npz")
    pr = np.load(RAW / 'run' / 'probe_times.npz')
    dyn_path = RAW / 'run' / 'window_dynamics_30s.npz'
    dyn = dict(np.load(dyn_path)) if dyn_path.exists() else {
        k: v for k, v in compute_window_dynamics(job).items() if k != 'E_check'
    }
    t10 = np.asarray(z['rec_steps'], float) * DT
    keep = {}
    for k, (a0, b0) in enumerate(E_WINDOWS):
        m = (t10 >= a0 - 1e-9) & (t10 <= b0 + 1e-9)
        keep[f'E_win{k}'] = z['E_rec'][m].astype(np.float32)
        keep[f't_win{k}'] = t10[m]
    np.savez_compressed(OUT / 'fig1_example_run.npz', fly=np.array(FLY), start_s=START, rule=np.array('DA_k10'),
                        traj=np.array(a.traj), eta_scale=SCALE, duration_s=600.0, t_rec=t10,
                        phase_10ms=z['phase_10ms'], heading_10ms=z['heading_10ms'],
                        eta_10ms=z['eta_10ms'], v_10ms=z['v_10ms'],
                        snaps=z['snaps'], snap_s=10.0, W_final=z['W_final'], probe_times=pr['times'],
                        probe_cues=pr['cues'], probe_resp=pr['resp'], probe_rmse_free=pr['rmse_free_run'],
                        E_windows=np.array(E_WINDOWS), **keep, **dyn)
    if (RAW / 'pi_replay_example.npz').exists():
        ex = np.load(RAW / 'pi_replay_example.npz')
        np.savez_compressed(OUT / 'pi_replay_example.npz', **{k: ex[k] for k in ex.files})
    if (RAW / 'pi_replay_windows.csv').exists():
        pd.read_csv(RAW / 'pi_replay_windows.csv').to_csv(OUT / 'pi_replay_windows.csv', index=False)
    s = np.load(RAW / 'signals.npz')
    np.savez_compressed(OUT / 'example_signals.npz', **{k: s[k] for k in s.files})
    print('packed example files into', OUT)


def cmd_dynamics30(a):
    """Update data/examples/fig1_example_run.npz in-place with the 0-30 s internal population & synapse states."""
    target = OUT / 'fig1_example_run.npz'
    if not target.exists():
        raise FileNotFoundError(f'{target} not found')
    existing = dict(np.load(target, allow_pickle=False))
    job = confirm_job('DA_k10', traj=a.traj)
    t0 = time.time()
    dyn = compute_window_dynamics(job)
    max_e_diff = float(np.max(np.abs(dyn['E_check'] - existing['E_win0'][:len(dyn['E_check'])])))
    for k, v in dyn.items():
        if k != 'E_check':
            existing[k] = v
    np.savez_compressed(target, **existing)
    print(f'Updated {target} in {time.time() - t0:.1f} s (max |E_check - E_win0[:3000]| = {max_e_diff:.3e})')


if __name__ == '__main__':
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument('cmd', choices=['replay', 'run', 'signals', 'pack', 'dynamics30'])
    ap.add_argument('--traj', default=TRAJ, help="trajectory preprocessing variant ('ds' default or 'orig')")
    args = ap.parse_args()
    {'replay': cmd_replay, 'run': cmd_run, 'signals': cmd_signals,
     'pack': cmd_pack, 'dynamics30': cmd_dynamics30}[args.cmd](args)

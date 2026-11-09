"""Example trajectories and model states for the illustration panels (Fig. 1 B-E; panel A of Figs 2-5; SI Fig. 5A).

Nothing here changes the model, the learning rules, the parameters or any reported statistic.  Every
quantity is produced by the official experiment code paths (experiments/path_integration.py, map_formation.py) on
one recorded trajectory chosen a priori: fly f06, formation start 0 s (the first trajectory and start of
the dataset).  The only addition is the recording-only `record_E` switch of hdx/kernel.py, verified to
leave every output bit-identical (tools/verify_record_patch.py).

Subcommands (run from the project root; numba required):
  python experiments/fig_examples.py replay     # 32 dark replays x {baseline, calibrated}; picks example window
  python experiments/fig_examples.py run        # one 600-s DAk10 formation run (confirm protocol) with EPG states
  python experiments/fig_examples.py signals    # learning-rate signals, D(t), PI perturbations, channel allocation
  python experiments/fig_examples.py pack       # write data/examples/*.npz|csv
"""
import argparse
import json
import sys
import time
from pathlib import Path

import _common  # noqa: F401  (paths, single thread)
import numpy as np
import pandas as pd

import map_formation as P4
from hdx import DATA_DIR, inputs
from hdx import pi as PI
from hdx.params import BIN, DT
from hdx.probes import frozen_probe, local_gain, map_from_weights, pi_trial, probe_metrics, wrap_deg
from hdx.signals import bin_means, build_rate, presyn_gate, speedup_needed
from hdx.sim import cue_path

ROOT = Path(__file__).resolve().parents[1]
RAW = DATA_DIR / 'examples' / 'runs'
OUT = ROOT / 'data' / 'examples'
FLY, START = 'f06', 0.0
SCALE = 0.037037                      # = --scales 0.037037 of the confirm/alloc/kinetics/pinoise suites
CAL_DARK = 'data/path_integration/calib_lin_x3_fast_dark.json'
E_WINDOWS = [(0.0, 60.0), (540.0, 600.0)]   # stored EPG-state windows (s), 10-ms resolution, float32


def confirm_job(rule='DA_k10', save_E=True, suite='confirm', max_s=600.0, tile=2, probe_times=None, noise='clean',
                fly=FLY, start=START, save_snaps=True):
    return dict(name=f"{fly}_s{int(start)}_{rule}_e{P4.fmt_scale(SCALE)}_{noise}", suite=suite, fly=fly,
                start_s=float(start), rule=rule, eta_scale=SCALE, noise=noise, pi='lin_x3_fast', calib=P4.CALIB,
                init='uniform', w0=0.25, tile=tile, max_s=max_s, schedule='light', light_s=40.0, dark_s=20.0,
                pin_tau=0.5, snap_s=10.0, probe_times=list(probe_times or P4.PT_LONG), save_snaps=save_snaps,
                formation_threshold_deg=10.0, save_E=save_E, **P4.parse_noise(noise))


def protocol_inputs(job):
    """The input-construction lines of p0_4_formation.job_form, unchanged."""
    v_full = inputs.fly_velocity(job['fly'])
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


def rate(rule, x):
    da_alt = {}
    key = speedup_needed(rule)
    if key is not None:
        da_alt[key] = inputs.dopamine(x['v'], burn_in=x['burn'], speedup=float(key)) / 2.1 * SCALE
    return build_rate(rule, x['da'], x['v'], x['opp'], da_alt=da_alt, v_burn=x['burn'])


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
    off = pd.read_csv(DATA_DIR / 'path_integration' / 'behavior_summary.csv', encoding='utf-8-sig')
    check = []
    for name, (var, cal) in {'baseline': ('orig_npy', 'raw'), 'calibrated': ('lin_x3_fast', 'cal')}.items():
        o = off[(off.variant == var) & (off.cal == cal)].iloc[0]
        d = df[df.pathway == name]
        for k_off, k_new in (('local_gain', 'local_gain'), ('rmse', 'rmse'), ('err20', 'abs_err_20s')):
            new = float(np.nanmedian(d[k_new]))   # pandas groupby median skips NaN
            check.append(dict(pathway=name, metric=k_off, archived=float(o[k_off]), regenerated=round(new, 3),
                              match_3dp=bool(abs(round(new, 3) - float(o[k_off])) < 5e-4)))
    check = pd.DataFrame(check)
    check.to_csv(RAW / 'pi_replay_check.csv', index=False)
    print(check.to_string())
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


# ------------------------------------------------------------------ one formation run with EPG states
def cmd_run(_):
    d = RAW / 'run'
    d.mkdir(parents=True, exist_ok=True)
    job = confirm_job('DA_k10', save_E=True)
    t0 = time.time()
    row = P4.job_form(job, d)
    print(f"run {job['name']}: {time.time() - t0:.0f} s; late RMSE {row['probe_rmse_late']:.3f}")
    z = dict(np.load(d / f"{job['name']}.npz"))
    cfg = PI.get(job['pi'], job['calib'])
    probes = {}
    for t in job['probe_times']:
        W = z['W_final'] if t >= 600 - 1e-9 else z['snaps'][int(round(t / job['snap_s']))]
        cues, resp, _ = frozen_probe(np.asarray(W, float) if t < 600 else W, Wpen=cfg['Wpen'], motor=cfg['motor'],
                                     prm=cfg['prm'])
        probes[int(t)] = (cues, resp, probe_metrics(cues, resp)['rmse_free'])
    # the stored snapshots are float32; the run itself used float64 states.  Report both for transparency.
    (d / f"{job['name']}_row.json").write_text(json.dumps(row, default=float, indent=1))
    np.savez_compressed(d / 'probe_times.npz', times=np.array(sorted(probes)), cues=probes[10][0],
                        resp=np.array([probes[t][1] for t in sorted(probes)]),
                        rmse_free_from_float32_snaps=np.array([probes[t][2] for t in sorted(probes)]),
                        rmse_free_run=np.array([row[f'probe_rmse_t{t}'] for t in sorted(probes)]))
    print('probe RMSE (run):', [round(row[f'probe_rmse_t{t}'], 3) for t in sorted(probes)])
    print('probe RMSE (float32 snaps):', [round(probes[t][2], 3) for t in sorted(probes)])


# ------------------------------------------------------------------ learning-rate signals and perturbations
def cmd_signals(_):
    RAW.mkdir(parents=True, exist_ok=True)
    out = {}
    x = protocol_inputs(confirm_job('fixed'))                       # 600-s confirm/alloc protocol
    for rule in ('fixed', 'DA_k10', 'vabs', 'DA'):
        eta, info = rate(rule, x)
        out[f'eta10ms_{rule}'] = bin_means(eta).astype(np.float32)
        out[f'eta_mean_{rule}'] = float(eta.mean())
    out['v10ms_600s'] = bin_means(x['v']).astype(np.float32)
    eta_src, _ = rate('DA_k10', x)
    occ = x['pre'].sum(axis=0)
    out['opp_channel_fixed'] = (float(rate('fixed', x)[0][0]) * occ)              # constant rate x occupancy
    out['opp_channel_DA_k10'] = (bin_means(eta_src)[:, None] * x['pre']).sum(axis=0)
    eta_al, info_al, lg = P4.alloc_rate('alloc_DA_k10', x['da'], x['v'], x['burn'], x['pre'], x['opp'])
    out['opp_channel_alloc'] = info_al['scale'] * occ * lg[0]
    out['alloc_l1_relative_error'] = info_al['alloc_l1_relative_error']
    out['alloc_capped_frac'] = info_al['alloc_capped_frac']
    out['occupancy_channel'] = occ
    # 300-s protocol (kinetics / pinoise): slow and accelerated dopamine-like signals, PI perturbations
    job = confirm_job('fixed', suite='kinetics', max_s=300.0, tile=1, probe_times=P4.PT_SHORT)
    y = protocol_inputs(job)
    out['v10ms_300s'] = bin_means(y['v']).astype(np.float32)
    out['D10ms_k1'] = bin_means(inputs.dopamine(y['v'], burn_in=y['burn'], speedup=1.0)).astype(np.float32)
    out['D10ms_k10'] = bin_means(inputs.dopamine(y['v'], burn_in=y['burn'], speedup=10.0)).astype(np.float32)
    cfg = PI.get('lin_x3_fast', P4.CALIB)
    for noise in ('add20', 'mul0.6', 'gain0.7'):
        jn = confirm_job('fixed', suite='pinoise', max_s=300.0, tile=1, probe_times=P4.PT_SHORT, noise=noise)
        _, vc = P4.motor_with_noise(y['v'], cfg, jn, inputs.FLIES.index(FLY))
        out[f'vpert10ms_{noise}'] = bin_means(vc).astype(np.float32)
    np.savez_compressed(RAW / 'signals.npz', **{k: np.asarray(v) for k, v in out.items()})
    run_npz = RAW / 'run' / f"{confirm_job('DA_k10')['name']}.npz"
    if run_npz.exists():
        same = np.array_equal(np.load(run_npz)['eta_10ms'], out['eta10ms_DA_k10'])
        print(f'DAk10 eta (re-derived) identical to the formation run: {same}')
    print({k: (np.round(v, 5) if np.ndim(v) == 0 else np.shape(v)) for k, v in out.items()})


# ------------------------------------------------------------------ package for plotting
def cmd_pack(_):
    OUT.mkdir(parents=True, exist_ok=True)
    job = confirm_job('DA_k10')
    z = np.load(RAW / 'run' / f"{job['name']}.npz")
    pr = np.load(RAW / 'run' / 'probe_times.npz')
    t10 = np.asarray(z['rec_steps'], float) * DT
    keep = {}
    for k, (a, b) in enumerate(E_WINDOWS):
        m = (t10 >= a - 1e-9) & (t10 <= b + 1e-9)
        keep[f'E_win{k}'] = z['E_rec'][m].astype(np.float32)
        keep[f't_win{k}'] = t10[m]
    np.savez_compressed(OUT / 'fig1_example_run.npz', fly=np.array(FLY), start_s=START, rule=np.array('DA_k10'),
                        eta_scale=SCALE, duration_s=600.0, t_rec=t10, phase_10ms=z['phase_10ms'],
                        heading_10ms=z['heading_10ms'], eta_10ms=z['eta_10ms'], v_10ms=z['v_10ms'],
                        snaps=z['snaps'], snap_s=10.0, W_final=z['W_final'], probe_times=pr['times'],
                        probe_cues=pr['cues'], probe_resp=pr['resp'], probe_rmse_free=pr['rmse_free_run'],
                        E_windows=np.array(E_WINDOWS), **keep)
    ex = np.load(RAW / 'pi_replay_example.npz')
    np.savez_compressed(OUT / 'pi_replay_example.npz', **{k: ex[k] for k in ex.files})
    pd.read_csv(RAW / 'pi_replay_windows.csv').to_csv(OUT / 'pi_replay_windows.csv', index=False)
    s = np.load(RAW / 'signals.npz')
    np.savez_compressed(OUT / 'example_signals.npz', **{k: s[k] for k in s.files})
    print('packed example files into', OUT)

if __name__ == '__main__':
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument('cmd', choices=['replay', 'run', 'signals', 'pack'])
    a = ap.parse_args()
    {'replay': cmd_replay, 'run': cmd_run, 'signals': cmd_signals, 'pack': cmd_pack}[a.cmd](a)

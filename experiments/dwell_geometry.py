"""Test of the geometric account in the Discussion.

Claim: a visual channel j learns only while the landmark lies within ~+-10 deg of theta_j.  The learned weights are a
weighted record of the EPG states present at those moments (Supplementary Note 2): to first order in the weight change,
    phi_j = arg sum_t eta(t) l_j p_j(t) PV(t),      PV(t) = sum_i E_i(t) exp(i theta_i)  (EPG population vector),
because sum_i exp(i theta_i) (W0 - T_i) = (Wmax/E0) PV when no unit saturates.  If the fly dwells at a heading inside
the window, the record is dominated by one offset heading and phi_j is pulled toward it, which compresses the map around
frequently occupied headings.  A channel-specific constant l_j (Alloc) cancels from the argument and cannot remove this
bias; a movement gate down-weights dwell periods.  Predictions tested here:
  P1  learned residuals under Fixed follow the dwell-bias field b_j predicted from the trajectory alone;
  P2  Alloc has essentially the same residual pattern as Fixed;
  P3  the residuals are smaller and less dwell-driven under DA_k10;
  P4  the map is compressed where the fly spends time (occupancy-weighted local slope dphi/dtheta < 1).

Subcommands (run from the project root):
  simulate  official formation runs (map_formation.job_form, alloc-suite settings: 600 s, s = 0.037, calibrated PEN
            pathway) for fixed, alloc_DA_k10 and DA_k10 -> data/dwell_geometry/runs/<name>.npz.  The files have
            the same format as the local data/map_formation/alloc/*.npz, so `analyze --runs data/map_formation/alloc` reuses the
            existing weights directly.
  predict   trajectory-only first-order bias fields for all 32 fly-starts (no network simulation).
  analyze   learned map residuals from W_final and the final frozen probes, compared with the predicted fields.
"""
import argparse
import json
import re
import sys
import time
from pathlib import Path

import _common  # noqa: F401
import numpy as np
import pandas as pd

import fig_examples as FX
import map_formation as P4
from hdx import DATA_DIR, inputs
from hdx.signals import bin_means

OUT = DATA_DIR / 'dwell_geometry'
TH = np.arange(1, 65) * 2 * np.pi / 64            # preferred directions of the 64 units (rad)
DTH = 2 * np.pi / 64
WMAX = 0.8
RULES = ('fixed', 'alloc_DA_k10', 'DA_k10')
NAME = re.compile(r'^(f\d+)_s(\d+)_(.+)_e([0-9.]+)_(\w+)\.npz$')


def wrap(a):
    return (a + np.pi) % (2 * np.pi) - np.pi


# ------------------------------------------------------------------ simulations (official code path)
def cmd_simulate(a):
    d = OUT / 'runs'
    d.mkdir(parents=True, exist_ok=True)
    for st in a.starts:
        for fly in inputs.FLIES:
            for rule in a.rules:
                job = FX.confirm_job(rule, save_E=False, suite='alloc', fly=fly, start=st, save_snaps=False)
                if (d / f"{job['name']}.npz").exists():
                    continue
                t0 = time.time()
                row = P4.job_form(job, d)
                (d / f"{job['name']}_row.json").write_text(json.dumps(row, default=float))
                print(f"{job['name']}: late {row['probe_rmse_late']:.3f}  ({time.time() - t0:.0f} s)", flush=True)


# ------------------------------------------------------------------ trajectory-only first-order fields
def trajectory_fields(fly, start, rules=('fixed', 'DA_k10')):
    job = FX.confirm_job('fixed', save_E=False, suite='alloc', fly=fly, start=start, save_snaps=False)
    x = FX.protocol_inputs(job)
    psi = x['mu'][_common.bin_end_index(x['T'])]               # true heading = landmark position, 10-ms bins (rad)
    pre = x['pre']                                             # presynaptic factor p_j, bins x 64
    rel = np.exp(1j * (psi[:, None] - TH[None, :]))            # heading sample relative to theta_j
    z = {}
    for rule in rules:
        eta, _ = FX.rate(rule, x)
        z[rule] = (bin_means(eta)[:, None] * pre * rel).sum(axis=0)
    occ = pre.sum(axis=0)
    return z, occ / occ.sum()


def field_residual(z):
    """Predicted residual of each channel after removing one global offset (as for the learned map)."""
    ok = np.abs(z) > 1e-12 * np.abs(z).max()
    off = np.angle(np.mean(np.exp(1j * np.angle(z[ok]))))
    r = wrap(np.angle(z) - off)
    r[~ok] = np.nan
    return r


def learned_residual(W):
    d = np.clip(WMAX - W, 0.0, None)
    z = (np.exp(1j * TH)[:, None] * d).sum(axis=0)
    sharp = np.abs(z) / np.maximum(d.sum(axis=0), 1e-12)
    phi = np.angle(z)
    ok = sharp > 1e-6
    off = np.angle(np.mean(np.exp(1j * (phi[ok] - TH[ok]))))
    r = wrap(phi - TH - off)
    r[~ok] = np.nan
    return r


def local_slope(r):
    """d(phi)/d(theta) = 1 + d(residual)/d(theta), circular central differences."""
    return 1.0 + wrap(np.roll(r, -1) - np.roll(r, 1)) / (2 * DTH)


def occ_weighted_slope(r, occ):
    s = local_slope(r)
    ok = np.isfinite(s)
    return float(np.sum(occ[ok] * s[ok]) / np.sum(occ[ok]))


def corr(a, b):
    ok = np.isfinite(a) & np.isfinite(b)
    return float(np.corrcoef(a[ok], b[ok])[0, 1]) if ok.sum() > 3 else np.nan


def cmd_predict(a):
    OUT.mkdir(parents=True, exist_ok=True)
    rows, store = [], {}
    for fly in inputs.FLIES:
        for st in P4.STARTS:
            z, occ = trajectory_fields(fly, st)
            bF, bD = field_residual(z['fixed']), field_residual(z['DA_k10'])
            store[f'{fly}_s{int(st)}'] = dict(bF=bF, bD=bD, occ=occ)
            rows.append(dict(fly=fly, start=st, rms_bias_fixed_deg=np.degrees(np.sqrt(np.nanmean(bF ** 2))),
                             rms_bias_DA_k10_deg=np.degrees(np.sqrt(np.nanmean(bD ** 2))),
                             occ_slope_fixed=occ_weighted_slope(bF, occ), occ_slope_DA_k10=occ_weighted_slope(bD, occ),
                             occ_peak_frac=float(np.sort(occ)[-8:].sum())))
    df = pd.DataFrame(rows)
    df.to_csv(OUT / 'predicted_fields.csv', index=False)
    np.savez_compressed(OUT / 'predicted_fields.npz', **{f'{k}_{q}': v[q] for k, v in store.items() for q in v})
    fm = df.groupby('fly').mean(numeric_only=True)
    print(fm.drop(columns='start').round(3).to_string())
    print('\nfly means:', fm.drop(columns='start').mean().round(3).to_dict())


# ------------------------------------------------------------------ analysis of learned weights
def first_order_fields(z, pre):
    """First-order prediction of each channel's learned direction from the recorded run (50-ms samples):
    with the network's own bump phase (psi_hat) and with the true heading (psi = landmark position)."""
    ph = np.asarray(z['phase'], float)
    hd = np.asarray(z['heading'], float)
    n = min(len(ph), len(hd), len(pre[::5]))
    eta = np.asarray(z['eta_10ms'], float)[::5][:n]
    w = eta[:, None] * pre[::5][:n]
    zhat = (w * np.exp(1j * (ph[:n, None] - TH[None, :]))).sum(axis=0)
    ztru = (w * np.exp(1j * (hd[:n, None] - TH[None, :]))).sum(axis=0)
    return field_residual(zhat), field_residual(ztru)


def rms_deg(x):
    return float(np.degrees(np.sqrt(np.nanmean(x ** 2))))


def discrepancy_by_speed(z):
    """RMS of the offset-free bump-landmark discrepancy psi_hat - psi in slow (<10 deg/s), intermediate and fast
    (>=60 deg/s) 50-ms samples, and its learning-rate-weighted RMS (the part that enters the weights)."""
    ph, hd = np.asarray(z['phase'], float), np.asarray(z['heading'], float)
    v = np.abs(np.asarray(z['v_10ms'], float))[::5]
    eta = np.asarray(z['eta_10ms'], float)[::5]
    n = min(len(ph), len(hd), len(v), len(eta))
    d = wrap(ph[:n] - hd[:n])
    d = wrap(d - np.angle(np.mean(np.exp(1j * d))))
    v, eta = v[:n], eta[:n]
    out = {}
    for lab, m in (('slow', v < 10), ('mid', (v >= 10) & (v < 60)), ('fast', v >= 60)):
        out[f'discrepancy_rms_{lab}_deg'] = rms_deg(d[m]) if m.any() else np.nan
    out['discrepancy_rms_eta_weighted_deg'] = float(np.degrees(np.sqrt(np.sum(eta * d ** 2) / np.sum(eta))))
    return out


def cmd_analyze(a):
    runs = Path(a.runs)
    raw = np.load(OUT / 'predicted_fields.npz')
    pred = {k.replace('.0_', '_'): raw[k] for k in raw.files}     # accept float-start keys
    files = []
    for f in sorted(runs.glob('*.npz')):
        m = NAME.match(f.name)
        if m and m.group(3) in a.rules and abs(float(m.group(4)) - 0.03704) < 1e-4 and m.group(5) == 'clean':
            files.append((f'{m.group(1)}_s{int(m.group(2))}', m.group(1), int(m.group(2)), m.group(3), f))
    rows, ex, cache = [], {}, {}
    for key, fly, st, rule, f in sorted(files):
        if key not in cache:
            cache.clear()
            job = FX.confirm_job('fixed', save_E=False, suite='alloc', fly=fly, start=st, save_snaps=False)
            cache[key] = FX.protocol_inputs(job)['pre']
        pre = cache[key]
        z = np.load(f)
        r = learned_residual(z['W_final'])
        bF, occ = pred[f'{key}_bF'], pred[f'{key}_occ']
        bhat, btru = first_order_fields(z, pre)
        cues, resp = np.asarray(z['probe_cues'], float), np.asarray(z['probe_resp'], float)
        dm = np.radians(((resp - cues) + 180) % 360 - 180)
        pres = wrap(dm - np.angle(np.mean(np.exp(1j * dm))))          # offset-free probe residual (rad)
        jc = (np.round(np.radians(cues) / DTH).astype(int) - 1) % 64      # channel at each probe position

        def at_cues(b):
            c = b[jc]
            return wrap(c - np.angle(np.nanmean(np.exp(1j * c))))
        rows.append(dict(
            fly=fly, start=st, rule=rule,
            probe_rmse_deg=rms_deg(pres),
            probe_rmse_minus_dwell_deg=rms_deg(wrap(pres - at_cues(btru))),
            probe_rmse_minus_firstorder_deg=rms_deg(wrap(pres - at_cues(bhat))),
            weight_resid_rms_deg=rms_deg(r),
            firstorder_rms_deg=rms_deg(bhat), dwell_rms_deg=rms_deg(btru),
            reference_part_rms_deg=rms_deg(wrap(bhat - btru)),
            corr_resid_firstorder=corr(r, bhat), corr_resid_dwell=corr(r, btru),
            corr_resid_fixed_dwell_field=corr(r, bF),
            occ_slope=occ_weighted_slope(r, occ), occ_slope_dwell=occ_weighted_slope(btru, occ),
            corr_absresid_occ=corr(np.abs(r), occ), **discrepancy_by_speed(z)))
        if key == a.example:
            ex[rule] = np.stack([r, bhat, btru])
    df = pd.DataFrame(rows)
    if df.empty:
        raise SystemExit(f'no matching runs in {runs}')
    tag = a.tag or runs.name
    df.to_csv(OUT / f'analysis_{tag}.csv', index=False)
    if ex:
        np.savez_compressed(OUT / f'example_{tag}.npz', occ=pred[f'{a.example}_occ'], **ex)
    fm = df.groupby(['rule', 'fly']).mean(numeric_only=True).drop(columns='start')
    print(f'runs analysed: {len(df)} {df.groupby("rule").size().to_dict()}')
    print(fm.groupby('rule').mean().T.round(3).to_string())
    rng = np.random.default_rng(1)
    out = []
    for metric in ('probe_rmse_deg', 'weight_resid_rms_deg', 'dwell_rms_deg', 'reference_part_rms_deg',
                   'probe_rmse_minus_dwell_deg', 'occ_slope'):
        piv = fm[metric].unstack('rule')
        for A, B in (('DA_k10', 'fixed'), ('DA_k10', 'alloc_DA_k10'), ('alloc_DA_k10', 'fixed')):
            if A in piv and B in piv:
                d = (piv[A] - piv[B]).dropna().to_numpy()
                if len(d) < 2:
                    continue
                bs = rng.choice(d, (10000, len(d))).mean(axis=1)
                out.append(dict(metric=metric, contrast=f'{A} - {B}', mean=d.mean(), ci_low=np.percentile(bs, 2.5),
                                ci_high=np.percentile(bs, 97.5), n=len(d), n_neg=int((d < 0).sum())))
    ct = pd.DataFrame(out)
    ct.to_csv(OUT / f'contrasts_{tag}.csv', index=False)
    print(ct.round(3).to_string(index=False))


if __name__ == '__main__':
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = ap.add_subparsers(dest='cmd', required=True)
    s = sub.add_parser('simulate')
    s.add_argument('--starts', type=float, nargs='+', default=[0.0])
    s.add_argument('--rules', nargs='+', default=list(RULES))
    sub.add_parser('predict')
    z = sub.add_parser('analyze')
    z.add_argument('--runs', default=str(OUT / 'runs'))
    z.add_argument('--rules', nargs='+', default=list(RULES))
    z.add_argument('--example', default='f06_s0')
    z.add_argument('--tag', default=None)
    a = ap.parse_args()
    {'simulate': cmd_simulate, 'predict': cmd_predict, 'analyze': cmd_analyze}[a.cmd](a)

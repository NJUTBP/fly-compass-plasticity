#!/usr/bin/env python3
"""Figure 1. Network dynamics and learning of a visual-to-compass map from uninformative visual synapses.
(Numbering and labels revised 2026-10-29 to match the manuscript).

  A  hand-drawn model schematic from assets/Fig1A.pdf (kept as vector artwork)
  B  path integration in darkness: one recorded 20-s window replayed through the baseline and the
     calibrated P-EN pathway (window with the median calibrated RMSE of the 32 windows)
  C  protocol of the 600-s learning run (frozen-weight probe times) and its first 30 s: angular velocity
     (v > 0 = clockwise turn viewed from above, labelled CW/CCW at the right edge),
     learning-rate signal, E-PG population activity with the landmark position
  D  visual weights W_ij after 10, 60 and 600 s (one shared colour scale)
  E  frozen-probe readout of the same run: probe errors after removal of the global offset

Data: data/examples/pi_replay_example.npz (B), data/examples/fig1_example_run.npz (C-E),
      data/examples/example_signals.npz (Constant rate in C).  Produced by experiments/fig_examples.py
      (fly f06, start 0 s, DA_k10, s = 0.037, 600 s, calibrated P-EN pathway).
"""
import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parent))

import matplotlib
import numpy as np
from matplotlib.patches import Rectangle

import figstyle as fs
import sources as src
from pdf_panels import add_pdf_panel, save_with_pdf_panels

STEM = 'Fig1'
C = fs.C
WIN_C = (0.0, 30.0)
SNAP_T = (10, 60, 600)
X0, XW = 1.35, 11.55          # left edge and width of the panel-C time axes (cm)
LOWER_ROW_UP = 0.7             # move panels C-E up by 0.4 cm to tighten the A/B-to-C gap
# Sign convention of the angular velocity v (hdx/inputs.fly_velocity passes the recorded sign through unchanged):
# v > 0 is a clockwise (rightward) turn of the fly viewed from above (curved arrow in panel A).  Positive v drives
# the even-numbered P-EN_R units (1-based numbering, right bridge) and moves both the landmark position mu
# and the E-PG bump toward larger theta, i.e. counterclockwise on the rings of panel A.
V_SIGN_LABELS = ('CW', 'CCW')  # direct labels for v > 0 and v < 0 in panel C


def protocol(fig, y, times):
    """600-s learning run on a linear time axis: probe times (triangles) and the segment shown below (dark)."""
    ax = fs.axes(fig, X0, y, XW, 0.9)
    ax.set_axis_off()
    ax.set(xlim=(0, 600), ylim=(0, 1))
    ax.add_patch(Rectangle((0, 0), 600, 0.2, fc=C['light'], ec='none'))
    ax.add_patch(Rectangle((0, 0), WIN_C[1], 0.2, fc=C['ink'], ec='none'))
    for t in times:
        ax.plot([t], [0.47], marker='v', ms=4.4, color=C['ink'], ls='none', clip_on=False)
        ax.text(t, 0.66, f'{t:g}' + (' s' if t == max(times) else ''), ha='center' if t < max(times) else 'left',
                va='bottom', fontsize=fs.FS)
    tr = ax.transAxes
    ax.text(-0.012, 0.47, 'Probes', transform=tr, ha='right', va='center', fontsize=fs.FS)
    ax.text(-0.012, 0.10, 'Learning', transform=tr, ha='right', va='center', fontsize=fs.FS)
    return ax


def nice_top(v):
    """Upper limit slightly above v and the largest round tick below it."""
    mag = 10 ** np.floor(np.log10(v))
    tick = max(s * mag for s in (1, 2, 4, 5, 8) if s * mag <= v)
    return v * 1.08, tick


def make(outdir=fs.FIG_DIR, formats=fs.FORMATS):
    sd = fs.SourceData()
    run = src.examples('run')
    rep = src.examples('replay')
    sig = src.examples('signals')
    fig = fs.new_fig_cm(18.15)
    dth = 360.0 / 64

    # ---- A: hand-drawn model schematic, placed at its original aspect ratio
    fs.letter(fig, 0.0, 0.0, 'A')
    add_pdf_panel(fig, 'Fig1A.pdf', 0.25, 0.35, 8.1)

    # ---- B: path integration in darkness (one recorded window; height compressed ~10% to 4.05 cm, 5 y-ticks)
    fs.letter(fig, 8.95, 0.0, 'B')
    ax = fs.axes(fig, 9.8, 0.65, 3.5, 4.05)
    t = rep['t']
    ends = {k: float(rep[k][-1]) for k in ('true', 'bump_calibrated', 'bump_baseline')}
    if abs(ends['true'] - ends['bump_calibrated']) < 22:          # keep the direct labels apart
        mid = 0.5 * (ends['true'] + ends['bump_calibrated'])
        hi_k, lo_k = ('true', 'bump_calibrated') if ends['true'] >= ends['bump_calibrated'] else ('bump_calibrated', 'true')
        ends[hi_k], ends[lo_k] = mid + 11, mid - 11
    for key, col, lw, ls, lab in [('true', C['heading'], 1.5, '-', 'True heading'),
                                  ('bump_calibrated', C['pi_cal'], 1.3, '-', 'Calibrated'),
                                  ('bump_baseline', C['pi_orig'], 1.3, (0, (3, 1.5)), 'Baseline')]:
        y = rep[key].astype(float)
        ax.plot(t, y, color=col, lw=lw, ls=ls, zorder=3 if key == 'true' else 2)
        fs.end_label(ax, ends[key], lab, color=col)
        sd.add_many('B', key, t, y, quantity='cumulative displacement (deg) in darkness, 10-ms samples',
                    fly=str(rep['fly']), window=int(rep['window']), source='examples/pi_replay_example.npz')
    lo_ = float(min(rep[k].min() for k in ('true', 'bump_calibrated', 'bump_baseline')))
    hi_ = float(max(rep[k].max() for k in ('true', 'bump_calibrated', 'bump_baseline')))
    ylo_b, yhi_b = 45 * np.floor(lo_ / 45), 45 * np.ceil(hi_ / 45)
    yt_b = [-180, -90, 0, 90, 135] if (ylo_b == -180 and yhi_b == 135) else list(np.linspace(ylo_b, yhi_b, 5))
    ax.set(xlim=(0, 20), xticks=[0, 5, 10, 15, 20], ylim=(ylo_b, yhi_b), yticks=yt_b,
           xlabel='Time in darkness (s)', ylabel='Displacement (\u00b0)')
    ax.set_yticklabels([fs.signed(v, 0) for v in yt_b])
    sd.add('B', 'window RMSE', 'calibrated', float(rep['rmse_calibrated']), baseline=float(rep['rmse_baseline']),
           selection=str(rep['selection']), source='examples/pi_replay_example.npz')

    # ---- C: protocol and the first 30 s of learning (angular coordinate unified to [0, 360) deg as in D and E)
    fs.letter(fig, 0.0, 6.55 - LOWER_ROW_UP, 'C')
    times = [int(v) for v in run['probe_times']]
    axp = protocol(fig, 6.8 - LOWER_ROW_UP, times)
    sd.add_many('C', 'frozen-probe times (s)', times, [1] * len(times), source='examples/fig1_example_run.npz')
    tb = (np.arange(len(run['v_10ms'])) + 1) * 0.01
    m = (tb > WIN_C[0]) & (tb <= WIN_C[1])
    ax = fs.axes(fig, X0, 8.35 - LOWER_ROW_UP, XW, 1.05)
    ax.plot(tb[m], run['v_10ms'][m], color=C['ink'], lw=0.7)
    ax.set(xlim=WIN_C, ylim=(-620, 620), yticks=[-500, 0, 500])
    ax.set_yticklabels([fs.MINUS + '500', '0', '500'])
    ax.set_ylabel(r'$v$ (' + fs.DEG_S + ')', labelpad=1)
    fs.end_label(ax, 380, V_SIGN_LABELS[0], color=C['muted'])     # v > 0: clockwise turn
    fs.end_label(ax, -380, V_SIGN_LABELS[1], color=C['muted'])    # v < 0: counterclockwise turn
    fs.hide_x(ax)
    fs.zoom_lines(fig, axp, WIN_C[0], WIN_C[1], 0.0, ax)
    sd.add_many('C', 'angular velocity v (deg/s), 10-ms bin means', tb[m], run['v_10ms'][m],
                source='examples/fig1_example_run.npz')
    ax = fs.axes(fig, X0, 9.57 - LOWER_ROW_UP, XW, 0.95)
    eta = run['eta_10ms'].astype(float)
    fixed = float(sig['eta_mean_fixed'])
    ytop, ytick = nice_top(float(max(eta[m].max(), fixed)))
    ax.plot(tb[m], eta[m], color=C['DA_k10'], lw=1.0)
    fs.ref_h(ax, fixed, color=C['fixed'], lw=0.9, ls=(0, (3, 1.5)))
    ax.set(xlim=WIN_C, ylim=(0, ytop), yticks=[0, ytick])
    ax.set_yticklabels(['0', f'{ytick:g}'])
    ax.set_ylabel(r'$\eta$ (s$^{-1}$)', labelpad=1)
    fs.end_label(ax, 0.62 * ytop, fs.DA_K10, color=C['DA_k10'])
    fs.end_label(ax, fixed, 'Constant', color=C['fixed'], va='top')
    fs.hide_x(ax)
    sd.add_many('C', 'eta(t) DA_k10 (1/s), 10-ms bin means', tb[m], run['eta_10ms'][m],
                source='examples/fig1_example_run.npz')
    sd.add('C', 'eta Constant (1/s), budget-matched constant', 'all t', fixed, source='examples/example_signals.npz')
    yh, hh = 10.72 - LOWER_ROW_UP, 2.5
    ax = fs.axes(fig, X0, yh, XW, hh, frame=True)
    te = run['t_win0']
    me = (te > WIN_C[0]) & (te <= WIN_C[1])
    E = np.roll(run['E_win0'][me].astype(float), 1, axis=1)          # rows ordered from 0 deg (unit 64) to 354.4 deg
    im = ax.imshow(E.T, origin='lower', aspect='auto', cmap=fs.PARULA, vmin=0, vmax=1, interpolation='nearest',
                   extent=[te[me][0] - 0.005, te[me][-1] + 0.005, -dth / 2, 360 - dth / 2], rasterized=True)
    hd = np.degrees(run['heading_10ms'].astype(float)) % 360
    tr = run['t_rec']
    mh = (tr > WIN_C[0]) & (tr <= WIN_C[1])
    hh_, tt = hd[mh], tr[mh]
    brk = np.flatnonzero(np.abs(np.diff(hh_)) > 180) + 1             # no vertical jumps at the 0/360 seam
    ax.plot(np.insert(tt, brk, np.nan), np.insert(hh_, brk, np.nan), color=C['landmark'], lw=1.1,
            path_effects=fs.halo(2.1), solid_capstyle='round')
    yl = (-dth / 2, 360 - dth / 2)
    yt = [0, 90, 180, 270]
    ylab = ['0', '90', '180', '270']
    ax.set(xlim=WIN_C, ylim=yl, yticks=yt, xticks=np.arange(0, 31, 5), xlabel='Learning time (s)',
           ylabel=r'E-PG unit $\theta_i$ (' + fs.DEG + ')')
    ax.set_yticklabels(ylab)
    axr = ax.twinx()
    axr.set(ylim=yl, yticks=yt)
    axr.set_yticklabels(ylab)
    axr.tick_params(axis='y', colors=C['landmark'], length=2.6, width=fs.LW_AX)
    for sp in axr.spines.values():
        sp.set_visible(False)
    axr.set_ylabel(r'$\mu$ (' + fs.DEG + ')', color=C['landmark'], labelpad=2)
    fs.colorbar_top(fig, im, X0 + XW + 1.25, yh + 0.45, 0.18, hh - 0.45, r'$E_i$', ticks=[0, 0.5, 1],
                    ticklabels=['0', '0.5', '1'])
    sd.add('C', 'E-PG activity E_i (dimensionless), 10-ms samples, 0-30 s', 'see file',
           'examples/fig1_example_run.npz: E_win0 rows with t_win0 in (0, 30] s; columns rolled by +1 (0 deg first)',
           min=float(E.min()), max=float(E.max()), source='examples/fig1_example_run.npz')
    sd.add_many('C', 'landmark position mu(t) wrapped to [0, 360) (deg)', tt, hh_, source='examples/fig1_example_run.npz')

    # ---- D: visual weights W_ij after 10, 60 and 600 s (shared colour scale centred on the uniform start)
    yd, sz = 14.85 - LOWER_ROW_UP, 2.25
    fs.letter(fig, 0.0, 14.15 - LOWER_ROW_UP, 'D')
    snaps = run['snaps'].astype(float)
    w0 = float(np.median(snaps[0]))
    mats = {t_: (run['W_final'] if t_ == 600 else snaps[int(t_ / float(run['snap_s']))]).astype(float) for t_ in SNAP_T}
    dev = max(float(np.abs(Wm - w0).max()) for Wm in mats.values())
    mag = 10 ** np.floor(np.log10(dev))
    lim = np.ceil(dev / mag * 2) / 2 * mag                       # e.g. 0.026 -> 0.03, 0.031 -> 0.035
    norm = matplotlib.colors.Normalize(vmin=w0 - lim, vmax=w0 + lim)
    for k, t_ in enumerate(SNAP_T):
        a = fs.axes(fig, X0 + k * 2.42, yd, sz, sz, frame=True)
        Wm = np.roll(np.roll(mats[t_], 1, axis=0), 1, axis=1)
        imw = a.imshow(Wm, origin='lower', cmap=fs.PARULA, norm=norm, interpolation='nearest',
                       extent=[-dth / 2, 360 - dth / 2, -dth / 2, 360 - dth / 2], rasterized=True)
        a.set(xticks=[0, 180], yticks=[0, 180], xlim=(-dth / 2, 360 - dth / 2), ylim=(-dth / 2, 360 - dth / 2))
        a.set_title(f'{t_} s', pad=3)
        if k == 0:
            a.set_ylabel(r'E-PG unit $\theta_i$ (' + fs.DEG + ')')
        else:
            a.tick_params(labelleft=False)
        if k == 1:
            a.set_xlabel(r'RU $\theta_j$ (' + fs.DEG + ')')
        sd.add('D', f'W at {t_} s', 'see file',
               f'examples/fig1_example_run.npz: {"W_final" if t_ == 600 else f"snaps[{int(t_ / 10)}]"}; rows/cols rolled by +1',
               min=float(mats[t_].min()), max=float(mats[t_].max()), initial_uniform=w0,
               source='examples/fig1_example_run.npz')
    tk = [w0 - lim, w0, w0 + lim]
    fs.colorbar_top(fig, imw, X0 + 3 * 2.42 - 0.05, yd + 0.4, 0.18, sz - 0.4, r'$W_{ij}$', ticks=tk,
                    ticklabels=[f'{round(v, 3):g}' for v in tk])

    # ---- E: frozen-probe readout of the same run
    fs.letter(fig, 10.0, 14.15 - LOWER_ROW_UP, 'E')
    ax = fs.axes(fig, 11.25, yd, 3.5, sz)
    cues = run['probe_cues'].astype(float)
    ptimes = list(run['probe_times'])
    look = {10: dict(col=fs.blend(C['DA_k10'], 0.40), filled=False),
            60: dict(col=fs.blend(C['DA_k10'], 0.72), filled=False),
            600: dict(col=C['DA_k10'], filled=True)}
    handles, allres = [], []
    for j, t_ in enumerate(SNAP_T):
        k = ptimes.index(t_)
        d = (run['probe_resp'][k] - cues + 180) % 360 - 180
        off = np.degrees(np.angle(np.mean(np.exp(1j * np.radians(d)))))
        res = (d - off + 180) % 360 - 180
        rmse = float(np.sqrt(np.mean(res ** 2)))
        assert abs(rmse - float(run['probe_rmse_free'][k])) < 0.01
        lk = look[t_]
        ax.plot(cues + (j - 1) * 4.5, res, 'o', ms=4.6, color=lk['col'], mec=lk['col'],
                mfc=lk['col'] if lk['filled'] else 'white', mew=1.0, clip_on=False, zorder=3 + j)
        handles.append(fs.marker_handle(f'{t_} s', 'o', lk['col'], lk['filled'], ms=4.6))
        allres.append(res)
        sd.add_many('E', f'probe error after offset removal, {t_} s', cues, res, global_offset_deg=off,
                    rmse_free=rmse, source='examples/fig1_example_run.npz (probe_resp)')
    fs.ref_h(ax, 0, ls='-', lw=0.6)
    top = float(np.ceil(np.abs(np.concatenate(allres)).max() / 10) * 10)
    yt = np.arange(-top, top + 1, 10 if top <= 30 else 20)
    ax.set(xlim=(-12, 350), xticks=[0, 90, 180, 270], ylim=(-top, top), yticks=yt,
           xlabel=r'Landmark position $\mu_m$ (' + fs.DEG + ')', ylabel=r'$\delta_m-\bar{\delta}$ (' + fs.DEG + ')')
    ax.set_yticklabels([fs.signed(v, 0) for v in yt])
    fs.legend_row(ax, handles, x=-0.02, y=1.04, handlelength=0.6, columnspacing=0.8)

    fs.qa(fig, STEM)
    paths = save_with_pdf_panels(fig, STEM, outdir, formats)
    sd.write(Path(outdir) / 'source_data' / f'{STEM}_source_data.csv')
    return paths


if __name__ == '__main__':
    make()

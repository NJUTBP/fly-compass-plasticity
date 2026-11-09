#!/usr/bin/env python3
"""Figure 2. Movement-gated plasticity improves map accuracy across learning rates.
(Numbering and labels revised 2026-10-29 to match the manuscript).

Data: data/map_formation/frontier_lowrate and data/map_formation/confirm (rule_means.csv, contrasts.csv);
      data/examples/example_signals.npz (panel A: learning-rate signals, fly f06, start 0 s, s = 0.037).
Layout: row 1 = A (signals) | B (learning-rate scan, main panel); row 2 = C | D | E.
"""
import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parent))

import numpy as np

import figstyle as fs
import sources as src

STEM = 'Fig2'
C = fs.C
RULES = ['fixed', 'DA_k10', 'vabs']
TIMES = [10, 30, 60, 120, 300, 600]
WIN = (20.0, 32.0)                         # 12-s segment of the example trajectory shown in A
ROW2_Y, ROW2_H = 5.4, 3.0


def panel_a(fig, sd, x0=1.15, w=6.45, y0=0.45):
    ex = src.examples('signals')
    v = ex['v10ms_600s'].astype(float)
    t = (np.arange(len(v)) + 1) * 0.01                    # end of each 10-ms bin
    m = (t > WIN[0]) & (t <= WIN[1])
    etas = {r: ex[f'eta10ms_{r}'].astype(float) for r in RULES}
    top = max(float(etas[r][m].max()) for r in RULES)
    ytop = float(np.ceil(top * 1e3 / 2) * 2) / 1e3 if top > 4e-3 else float(np.ceil(top * 1e3)) / 1e3
    hv = 0.95
    ax = fs.axes(fig, x0, y0, w, hv)
    ax.plot(t[m], v[m], color=C['ink'], lw=0.75)
    lim = float(np.ceil(np.abs(v[m]).max() / 100) * 100)
    ax.set(xlim=WIN, ylim=(-lim, lim), yticks=[-lim, 0, lim])
    ax.set_yticklabels([fs.signed(-lim, 0), '0', f'{lim:.0f}'])
    fs.hide_x(ax)
    ax.set_ylabel(r'$v$ (' + fs.DEG_S + ')', labelpad=1)
    sd.add_many('A', 'angular velocity v (deg/s), 10-ms bin means', t[m], v[m], source='example_signals.npz')
    hrow, gap = 0.5, 0.12
    y = y0 + hv + 0.25
    yeta = y
    axes = []
    for i, r in enumerate(RULES):
        a = fs.axes(fig, x0, y, w, hrow)
        a.plot(t[m], etas[r][m], color=C[r], lw=1.0)
        fs.ref_h(a, float(ex[f'eta_mean_{r}']), lw=0.6)
        a.set(xlim=WIN, ylim=(0, ytop), yticks=[0, ytop])
        a.set_yticklabels(['0', f'{ytop:g}'] if i == 0 else ['', ''])
        fs.end_label(a, 0.5 * ytop, fs.RULE_LABEL[r], color=C[r])
        sd.add_many('A', f'eta(t) {r} (1/s), 10-ms bin means', t[m], etas[r][m],
                    run_mean=float(ex[f'eta_mean_{r}']), source='example_signals.npz')
        if r != RULES[-1]:
            fs.hide_x(a)
        axes.append(a)
        y += hrow + gap
    axes[-1].set_xticks(np.arange(WIN[0], WIN[1] + 0.1, 2))
    axes[-1].set_xlabel('Time (s)')
    axes[1].set_ylabel(r'$\eta$ (s$^{-1}$)')                    # one label centred on the three rows
    for a in (ax, axes[1]):
        a.yaxis.set_label_coords(-0.105, 0.5)


def make(outdir=fs.FIG_DIR, formats=fs.FORMATS):
    lo, lc = src.suite('frontier_lowrate')
    cf, cc = src.suite('confirm')
    s_conf = float(cf.eta_scale.iloc[0])
    best = lo[lo.rule == 'fixed'].sort_values('probe_rmse_late').iloc[0]
    s_star = float(best.eta_scale)
    sd = fs.SourceData()
    fig = fs.new_fig_cm(9.4)
    late_all = lo[lo.rule.isin(RULES)].probe_rmse_late
    ylate = (float(np.floor(late_all.min() - 0.2)), float(np.ceil(late_all.max() + 0.2)))
    yt_late = np.arange(ylate[0], ylate[1] + 0.1, 1)

    # ---- A: learning-rate signals of the three rules on the same trajectory segment
    fs.letter(fig, 0.0, 0.0, 'A')
    panel_a(fig, sd)

    # ---- B: late error across the low-rate scan (main panel)
    fs.letter(fig, 8.75, 0.0, 'B')
    ax = fs.axes(fig, 9.95, 0.6, 4.8, 2.79)
    for r in RULES:
        s = lo[lo.rule == r].sort_values('eta_scale')
        fs.rule_plot(ax, s.eta_scale, s.probe_rmse_late, r)
        sd.add_many('B', r, s.eta_scale, s.probe_rmse_late, quantity='late RMSE, mean of 120/300/600-s probes',
                    source='data/map_formation/frontier_lowrate/rule_means.csv')
    fs.log_ticks(ax, 'x', [0.005, 0.01, 0.02, 0.05], lim=(0.0036, 0.065))
    ax.set(ylim=ylate, yticks=yt_late, xlabel=r'Learning-rate scale $s$', ylabel='Late RMSE (\u00b0)')
    fs.legend_row(ax, [fs.rule_handle(r) for r in RULES], handlelength=2.0)

    # ---- C: early versus late error across scales (same late-RMSE scale as B)
    fs.letter(fig, 0.0, 4.75, 'C')
    ax = fs.axes(fig, 1.15, ROW2_Y, 3.3, ROW2_H)
    for r in RULES:
        s = lo[lo.rule == r].sort_values('eta_scale')
        fs.rule_plot(ax, s.probe_rmse_early, s.probe_rmse_late, r)
        for e, xv, yv in zip(s.eta_scale, s.probe_rmse_early, s.probe_rmse_late):
            sd.add('C', r, xv, yv, eta_scale=e, x_quantity='early RMSE (10/30 s)', y_quantity='late RMSE',
                   source='data/map_formation/frontier_lowrate/rule_means.csv')
    early_all = lo[lo.rule.isin(RULES)].probe_rmse_early
    xl = (float(early_all.min()) - 0.6, float(early_all.max()) + 0.6)
    step = 1 if xl[1] - xl[0] <= 5 else 2
    xt = np.arange(np.ceil(xl[0] / step) * step, xl[1], step)
    ax.set(xlim=xl, xticks=xt, ylim=ylate, yticks=yt_late,
           xlabel='Early RMSE (\u00b0)', ylabel='Late RMSE (\u00b0)')

    # ---- D: time course at the pre-specified common scale
    fs.letter(fig, 4.85, 4.75, 'D')
    ax = fs.axes(fig, 6.0, ROW2_Y, 3.3, ROW2_H)
    for r in RULES:
        row = src.one(cf, rule=r)
        y = [float(row[f'probe_rmse_t{t}']) for t in TIMES]
        fs.rule_plot(ax, TIMES, y, r)
        sd.add_many('D', r, TIMES, y, quantity='frozen-probe RMSE', source='data/map_formation/confirm/rule_means.csv')
    fs.log_ticks(ax, 'x', TIMES, lim=(8.5, 690))
    fs.log_ticks(ax, 'y', [3, 5, 10, 20, 50], lim=(2.9, 62))
    fs.window_bar(ax, 120, 600)
    ax.set(xlabel='Learning time (s)', ylabel='Probe RMSE (\u00b0)')

    # ---- E: fly-paired effects; filled = pre-specified scale, open = best-tested constant-rate scale
    fs.letter(fig, 9.7, 4.75, 'E')
    ax = fs.axes(fig, 11.85, ROW2_Y, 2.9, ROW2_H)
    rows = []
    for r in ('DA_k10', 'vabs'):
        for table, scale, confirm, dy in ((cc, s_conf, True, 0.17), (lc, s_star, False, -0.17)):
            row = src.one(table, metric='probe_rmse_late', contrast=f'{r} \u2212 fixed', eta_scale=scale)
            rows.append(dict(label=f'{fs.RULE_LABEL[r]} \u2212 Constant', mean=float(row['mean']), lo=float(row.ci_low),
                             hi=float(row.ci_high), color=C[r], marker=fs.RULE_STYLE[r]['marker'], filled=confirm,
                             dy=dy, same_row=not confirm))
            sd.add('E', f'{r} - fixed', scale, float(row['mean']), ci_low=float(row.ci_low), ci_high=float(row.ci_high),
                   n=int(row.n), n_favor_gate=int(row.n_neg), p_t=float(row.p_t),
                   holm_p_t=float(row.holm_p_t) if confirm else float('nan'),
                   family='Confirm (Holm, 3 tests)' if confirm else 'exploratory, scale chosen from scan',
                   source=('confirm' if confirm else 'frontier_lowrate') + '.zip/contrasts.csv')
    fs.forest(ax, rows, 'Late RMSE difference (\u00b0)', (-3.6, 0.4))
    ax.set_xticks([-3, -2, -1, 0])
    ax.set_xticklabels([fs.MINUS + '3', fs.MINUS + '2', fs.MINUS + '1', '0'])
    fs.legend_row(ax, [fs.marker_handle(r'$s$ = ' + f'{s_conf:.3f}', 'o', C['ink'], True),
                       fs.marker_handle(r'$s$ = ' + f'{s_star:.4f}', 'o', C['ink'], False)],
                  x=1.0, y=1.03, loc='lower right', handlelength=0.6, columnspacing=0.8)

    fs.qa(fig, STEM)
    paths = fs.save(fig, STEM, outdir, formats)
    sd.write(Path(outdir) / 'source_data' / f'{STEM}_source_data.csv')
    return paths


if __name__ == '__main__':
    make()

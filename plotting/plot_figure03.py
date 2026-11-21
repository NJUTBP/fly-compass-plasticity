#!/usr/bin/env python3
"""Figure 3. Matching the allocation of learning across RUs does not reproduce the benefit of movement alignment.
(Numbering and labels revised 2026-10-29 to match the manuscript).

Data: data/map_formation/alloc (rule_means.csv, contrasts.csv, alloc_matching.csv), data/map_formation/confirm
      (rule_means.csv, contrasts.csv) and data/examples/example_signals.npz (panel A: per-channel nominal
      learning opportunity for fly f06, start 0 s, 600 s, s = 0.037, computed with map_formation.alloc_rate).
Layout: row 1 = A (per-channel opportunity) | B (speed at which weights changed); row 2 = C | D | E.
"""
import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parent))

import numpy as np

import figstyle as fs
import sources as src

STEM = 'Fig3'
C = fs.C
TIMES = [10, 30, 60, 120, 300, 600]
RULES = [('fixed', 'Constant'), ('alloc_DA_k10', 'RU-matched'), ('DA_k10', fs.DA_K10)]
SPEED_BINS = ['<10', '10\u201360', '\u226560']
ROW2_Y, ROW2_H = 5.4, 3.0


def make(outdir=fs.FIG_DIR, formats=fs.FORMATS):
    al, ac = src.suite('alloc')
    cf, cc = src.suite('confirm')
    match = src.alloc_matching().loc['alloc_DA_k10']
    l1_mean, l1_max, cap_mean, cap_max = (float(match.iloc[i]) for i in range(4))
    rows = {r: src.one(al, rule=r) for r, _ in RULES}
    a1 = src.one(ac, metric='probe_rmse_late', contrast='alloc_DA_k10 \u2212 fixed')
    a2 = src.one(ac, metric='probe_rmse_late', contrast='DA_k10 \u2212 alloc_DA_k10')
    c1 = src.one(cc, metric='probe_rmse_late', contrast='DA_k10 \u2212 DA_k10_shiftmean')
    a3 = src.one(ac, metric='probe_rmse_late', contrast='alloc_eq \u2212 fixed')   # exploratory, no family
    for r in (a1, a2, c1):
        assert bool(r['family']) and bool(r['family_complete']) and int(r['n']) == 8
    sd = fs.SourceData()
    fig = fs.new_fig_cm(9.4)

    # ---- A: learning opportunity of each visual channel (one trajectory)
    fs.letter(fig, 0.0, 0.0, 'A')
    ex = src.examples('signals')
    ax = fs.axes(fig, 1.15, 0.6, 6.95, 2.79)
    th = np.arange(1, 65) * 360.0 / 64
    top = 0.0
    for key, rule, every in [('opp_channel_fixed', 'fixed', (1, 6)), ('opp_channel_DA_k10', 'DA_k10', (0, 6)),
                             ('opp_channel_alloc', 'alloc', (3, 6))]:
        y = np.asarray(ex[key], float)
        y = y / y.mean()
        top = max(top, float(y.max()))
        fs.rule_plot(ax, th, y, rule, markevery=every, zorder=4 if rule == 'alloc' else 3)
        sd.add_many('A', f'{rule}: nominal opportunity per channel / channel mean', th, y,
                    source='example_signals.npz (map_formation.alloc_rate inputs; fly f06, start 0 s)')
    sd.add('A', 'alloc matching on this trajectory', 'relative L1 error', float(ex['alloc_l1_relative_error']),
           capped_fraction=float(ex['alloc_capped_frac']), source='example_signals.npz')
    ytop = float(np.ceil(top * 1.08 * 2) / 2)
    ax.set(xlim=(0, 360), xticks=[0, 90, 180, 270, 360], xlabel=r'RU $\theta_j$ (' + fs.DEG + ')',
           ylabel='Relative learning budget', ylim=(0, ytop), yticks=np.arange(0, ytop + 0.01, 1))
    fs.legend_row(ax, [fs.rule_handle(r, lab) for r, lab in RULES], handlelength=2.2)

    # ---- B: angular speed at which the realized weight change occurred (grouped by speed class)
    fs.letter(fig, 8.75, 0.0, 'B')
    ax = fs.axes(fig, 9.95, 0.6, 4.8, 2.79)
    fmax = 0.0
    for k, (key, name) in enumerate(RULES):
        slow, fast = float(rows[key].upd_frac_slow), float(rows[key].upd_frac_fast)
        fr = [slow, 1 - slow - fast, fast]
        fmax = max(fmax, max(fr))
        ax.bar(np.arange(3) + (k - 1) * 0.26, fr, width=0.24, zorder=2, **fs.rule_bar(key))
        for b, f in zip(SPEED_BINS, fr):
            sd.add('B', key, f'fraction of cumulative |dW| at {b} deg/s', f, source='data/map_formation/alloc/rule_means.csv')
        for col in ('upd_total', 'update_R_cv'):
            sd.add('B', key, {'upd_total': 'total cumulative |dW| (a.u.), not drawn',
                              'update_R_cv': 'CV of cumulative |dW| across R channels, not drawn'}[col],
                   float(rows[key][col]), source=f'data/map_formation/alloc/rule_means.csv ({col})')
    sd.add('B', 'alloc_DA_k10 matching', 'L1 relative error (mean, max), not drawn', l1_mean, max=l1_max,
           capped_fraction_mean=cap_mean, capped_fraction_max=cap_max, source='data/map_formation/alloc/alloc_matching.csv')
    ytop = float(np.ceil(fmax * 1.12 * 10) / 10)
    ax.set(xlim=(-0.55, 2.55), xticks=range(3), ylim=(0, ytop), yticks=np.arange(0, ytop + 0.01, 0.2),
           xlabel='Angular speed (' + fs.DEG_S + ')', ylabel=r'Fraction of $\Sigma|\Delta W|$')
    ax.set_xticklabels(SPEED_BINS)
    ax.tick_params(axis='x', length=0)
    leg = ax.legend(handles=[fs.patch_handle(lab, **fs.rule_bar(key)) for key, lab in RULES], loc='upper right',
                    bbox_to_anchor=(1.04, 1.02), handlelength=1.1, handleheight=0.9, labelspacing=0.25)
    leg.set_zorder(10)

    # ---- C: formation time course
    fs.letter(fig, 0.0, 4.75, 'C')
    ax = fs.axes(fig, 1.15, ROW2_Y, 3.0, ROW2_H)
    for key, name in RULES:
        y = [float(rows[key][f'probe_rmse_t{t}']) for t in TIMES]
        fs.rule_plot(ax, TIMES, y, key, label=name)
        sd.add_many('C', key, TIMES, y, quantity='frozen-probe RMSE', source='data/map_formation/alloc/rule_means.csv')
    fs.log_ticks(ax, 'x', TIMES, lim=(8.5, 690))
    fs.log_ticks(ax, 'y', [3, 5, 10, 20, 50], lim=(2.9, 62))
    fs.window_bar(ax, 120, 600, y=1.0)
    ax.set(xlabel='Learning time (s)', ylabel='Probe RMSE (\u00b0)')

    # ---- D: temporal displacement of the DA_k10 gate
    fs.letter(fig, 4.62, 4.75, 'D')
    ax = fs.axes(fig, 5.65, ROW2_Y, 3.0, ROW2_H)
    shifts = [0, 15, 30, 60, 90]
    names = ['DA_k10', 'DA_k10_s15', 'DA_k10_s30', 'DA_k10_s60', 'DA_k10_s90']
    vals = [float(src.one(cf, rule=n).probe_rmse_late) for n in names]
    sm = float(src.one(cf, rule='DA_k10_shiftmean').probe_rmse_late)
    fx = float(src.one(cf, rule='fixed').probe_rmse_late)
    ls_mean, ls_fixed = (0, (4, 2)), (0, (1.2, 1.2))
    fs.ref_h(ax, sm, color=C['shift'], ls=ls_mean, lw=0.9)
    fs.ref_h(ax, fx, color=C['fixed'], ls=ls_fixed, lw=0.9)
    ax.plot([0], [vals[0]], marker='s', ls='none', ms=5.2, color=C['DA_k10'], zorder=4, clip_on=False)
    ax.plot(shifts[1:], vals[1:], marker='v', ls='none', ms=5.6, mfc='white', mec=C['shift'], mew=1.1, zorder=4,
            clip_on=False)
    for s_, v, n in zip(shifts, vals, names):
        sd.add('D', n, s_, v, quantity='late RMSE', source='data/map_formation/confirm/rule_means.csv')
    sd.add('D', 'DA_k10_shiftmean', 'mean of 15-90 s', sm, source='data/map_formation/confirm/rule_means.csv')
    sd.add('D', 'fixed', 'reference', fx, source='data/map_formation/confirm/rule_means.csv')
    ylo, yhi = float(np.floor(min(vals + [fx]) - 0.6)), float(np.ceil(max(vals + [fx]) + 0.3))
    ax.set(xlim=(-6, 100), ylim=(ylo, yhi), xticks=shifts, yticks=np.arange(ylo, yhi + 0.1, 1),
           xlabel='Gate shift (s)', ylabel='Late RMSE (\u00b0)')
    leg = ax.legend(handles=[fs.marker_handle('Aligned', 's', C['DA_k10'], True, ms=5.2),
                             fs.marker_handle('Shifted', 'v', C['shift'], False, ms=5.6),
                             fs.line_handle('Shifted mean', C['shift'], ls_mean, 0.9),
                             fs.line_handle('Constant', C['fixed'], ls_fixed, 0.9)],
                    loc='lower right', bbox_to_anchor=(1.0, 0.0), handlelength=1.6, labelspacing=0.2,
                    borderaxespad=0.15)
    leg.set_zorder(10)

    # ---- E: fly-paired contrasts (filled, prespecified; open, exploratory)
    fs.letter(fig, 9.0, 4.75, 'E')
    ax = fs.axes(fig, 12.12, ROW2_Y, 2.63, ROW2_H)
    spec = [(a1, 'RU-matched \u2212 Constant', 'alloc', 'allocation', True),
            (a2, fs.DA_K10 + ' \u2212 RU-matched', 'DA_k10', 'allocation', True),
            (c1, fs.DA_K10 + ' \u2212 shifted', 'DA_k10', 'confirmatory', True),
            (a3, 'RU-uniform \u2212 Constant', 'alloc', 'exploratory', False)]
    frows = []
    for r, lab, rule, fam, pre in spec:
        frows.append(dict(label=lab, mean=float(r['mean']), lo=float(r.ci_low), hi=float(r.ci_high), color=C[rule],
                          marker=fs.RULE_STYLE[rule]['marker'], ms=fs.RULE_STYLE[rule]['ms'], filled=pre))
        sd.add('E', r.contrast, 'late RMSE difference', float(r['mean']), ci_low=float(r.ci_low),
               ci_high=float(r.ci_high), n=int(r.n), n_favor_first=int(r.n_neg), p_t=float(r.p_t),
               holm_p_t=float(r.holm_p_t) if pre else float('nan'), p_wilcoxon=float(r.p_wilcoxon),
               family=fam if pre else 'exploratory (no family)',
               source=('confirm' if fam == 'confirmatory' else 'alloc') + '.zip/contrasts.csv')
    fs.forest(ax, frows, 'Late RMSE difference (\u00b0)', (-4.2, 0.4))
    ax.set_xticks([-4, -3, -2, -1, 0])
    ax.set_xticklabels([fs.MINUS + str(k) for k in (4, 3, 2, 1)] + ['0'])

    fs.qa(fig, STEM)
    paths = fs.save(fig, STEM, outdir, formats)
    sd.write(Path(outdir) / 'source_data' / f'{STEM}_source_data.csv')
    return paths


if __name__ == '__main__':
    make()

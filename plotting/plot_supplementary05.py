#!/usr/bin/env python3
"""Supplementary Figure 5. Heading-wise allocation and manipulations of the learning target.
(Numbering and labels revised 2026-10-29 to match the manuscript; formerly Supplementary Figure 9).

Data: <supp-root>/analysis/a1/a1_fly_level.csv (heading-wise allocation suite) and
      <supp-root>/analysis/a2/a2_fly_level.csv (learning-target manipulations); 600-s runs at s = 0.037.
Layout: 2 rows x 3 columns (row 1 = A | B | C; row 2 = D | E | F).
  A  dwell and bump-landmark components of Heading-matched against bin width (DA_k10 and RU-matched as reference lines)
  B  movement gates against their heading-wise allocation (1 deg) and bin-shuffled versions (DA_k10 and Speed)
  C  RMS bump-landmark discrepancy by angular-speed bin (mean +/- s.e.m. across flies)
  D  frozen-probe RMSE at 600 s with the regular target, PF, TF and the idealized heading reference
  E  DA_k10 - Constant under TF with the von Mises and the empirical template, and their difference
  F  Heading-uniform - DA_k10 at 60-600 s and for late RMSE (moved from former Fig. 5D)
Run: python plotting/plot_supplementary05.py [--supp-root PATH]
"""
import argparse
import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parent))

import numpy as np
from matplotlib.lines import Line2D

import figstyle as base
import si_style as fs
import supp_sources as ss

STEM = 'S5_Fig'
C = fs.C
DPSI = [0.5, 1.0, 2.0, 5.625, 11.25, 22.5]
DPSI_LABELS = ['0.5', '1', '2', '5.6', '', '22.5']
RULES = [('fixed', 'Constant'), ('alloc_DA_k10', 'RU-matched'), ('apsi_DA_k10_d1', fs.APSI), ('shuf_DA_k10', 'Bin-shuffled'),
         ('DA_k10', fs.DA_K10), ('vabs', fs.SPEED)]
SPEED_BINS = ['<10', '10\u201360', '\u226560']
CONDS = [('clean', 'Regular'), ('pf', 'PF'), ('tf', 'TF'), ('ref4', 'Ideal ref.')]
TIMES = [60, 120, 300, 600]
ROW1_Y, ROW2_Y, H = 1.05, 6.45, 3.0
FIG_H = 10.45


def _key(rule):
    return base._KEY.get(rule, rule)


def _pt(ax, xs, ys, rule, filled=True, z=4):
    st, col = fs.RULE_STYLE[_key(rule)], C[_key(rule)]
    return ax.plot(xs, ys, ls='none', marker=st['marker'], ms=st['ms'], color=col,
                   mfc=(st['mfc'] or col) if filled else 'white', mec=fs.edge_color(rule), mew=st['mew'], zorder=z,
                   clip_on=False)


def _series(df, b, a, cond='clean'):
    return [ss.diff(df, f'probe_rmse_t{t}', b, a, cond) for t in TIMES]


def _draw_time(ax, rs, rule, filled, ls, xfac, sd, panel, name, source):
    key = _key(rule)
    st, col = fs.RULE_STYLE[key], C[key]
    xs = [t * xfac for t in TIMES]
    for x, r in zip(xs, rs):
        ax.plot([x, x], [r['ci_low'], r['ci_high']], color=col, lw=1.0, zorder=2, clip_on=False)
    ys = [r['mean'] for r in rs]
    ax.plot(xs, ys, color=col, ls=ls, lw=1.2, zorder=3, clip_on=False)
    ax.plot(xs, ys, ls='none', marker=st['marker'], ms=st['ms'], color=col,
            mfc=(st['mfc'] or col) if filled else 'white', mec=fs.edge_color(key), mew=st['mew'], zorder=4,
            clip_on=False)
    for t, r in zip(TIMES, rs):
        sd.add(panel, name, t, r['mean'], ci_low=r['ci_low'], ci_high=r['ci_high'], n=r['n'],
               n_negative=r['n_neg'], p_t=r['p_t'], p_wilcoxon=r['p_wilcoxon'], source=source)
    return ys


def make(outdir=fs.FIG_DIR / 'si', formats=fs.FORMATS):
    a1, a2 = ss.table('a1'), ss.table('a2')
    sd = fs.SourceData()
    fig = fs.new_fig_cm(FIG_H)

    # ---- A: components against bin width
    fs.letter(fig, 0.0, 0.0, 'A')
    ax = fs.axes(fig, 1.05, ROW1_Y, 3.3, H)
    for mcol, lab, filled, ls in (('dwell_rms_deg', 'Dwell', True, '-'),
                                  ('reference_part_rms_deg', 'Bump\u2013landmark', False, (0, (3, 1.5)))):
        m, lo, hi = zip(*[ss.mean_ci(ss.per_fly(a1, f'apsi_DA_k10_d{d:g}', mcol)) for d in DPSI])
        for x, a, b in zip(DPSI, lo, hi):
            ax.plot([x, x], [a, b], color=C['apsi'], lw=0.9, zorder=2, clip_on=False)
        ax.plot(DPSI, m, color=C['apsi'], ls=ls, lw=1.2, zorder=3)
        _pt(ax, DPSI, m, 'apsi_DA_k10_d1', filled=filled)
        fs.ref_h(ax, float(ss.per_fly(a1, 'DA_k10', mcol).mean()), color=C['DA_k10'], ls=(0, (3, 2)), lw=0.9)
        fs.ref_h(ax, float(ss.per_fly(a1, 'alloc_DA_k10', mcol).mean()), color=fs.edge_color('alloc'),
                 ls=(0, (1.2, 1.2)), lw=0.9)
        for d, a_, b_, c_ in zip(DPSI, m, lo, hi):
            sd.add('A', f'Heading-matched {lab} component (deg)', d, a_, ci_low=b_, ci_high=c_, source='a1_fly_level.csv')
    fs.log_ticks(ax, 'x', DPSI, DPSI_LABELS, lim=(0.36, 31))
    ax.set(ylim=(0, 4.6), yticks=[0, 1, 2, 3, 4], xlabel=r'Bin width $\Delta\psi$ (' + fs.DEG + ')',
           ylabel='RMS component (\u00b0)')
    st = fs.RULE_STYLE['apsi']
    fs.legend_row(ax, [Line2D([], [], color=C['apsi'], marker=st['marker'], ms=st['ms'], lw=1.2, label='Dwell'),
                       Line2D([], [], color=C['apsi'], marker=st['marker'], ms=st['ms'], mfc='white', lw=1.2,
                              ls=(0, (3, 1.5)), label='Bump\u2013landmark'),
                       fs.line_handle(fs.DA_K10, C['DA_k10'], (0, (3, 2)), 0.9),
                       fs.line_handle('RU-matched', fs.edge_color('alloc'), (0, (1.2, 1.2)), 0.9)],
                  x=-0.22, y=1.04, ncol=2, handlelength=1.4, columnspacing=0.45, handletextpad=0.3)

    # ---- B: movement gates against heading-wise allocation and rearrangement
    fs.letter(fig, 5.15, 0.0, 'B')
    ax = fs.axes(fig, 8.65, ROW1_Y, 2.25, H)
    rows = []
    for b, a, lab, rule in (('DA_k10', 'apsi_DA_k10_d1', fs.DA_K10 + ' \u2212 ' + fs.APSI, 'DA_k10'),
                            ('DA_k10', 'shuf_DA_k10', fs.DA_K10 + ' \u2212 Bin-shuffled', 'DA_k10'),
                            ('vabs', 'apsi_vabs_d1', fs.SPEED + ' \u2212 ' + fs.APSI, 'vabs'),
                            ('vabs', 'shuf_vabs', fs.SPEED + ' \u2212 Bin-shuffled', 'vabs')):
        r = ss.diff(a1, 'probe_rmse_late', b, a)
        rows.append(dict(label=lab, mean=r['mean'], lo=r['ci_low'], hi=r['ci_high'], color=C[rule],
                         marker=fs.RULE_STYLE[rule]['marker']))
        sd.add('B', f'{b} - {a}', 'late RMSE', r['mean'], ci_low=r['ci_low'], ci_high=r['ci_high'],
               n_first_better=r['n_neg'], p_t=r['p_t'], p_wilcoxon=r['p_wilcoxon'], source='a1_fly_level.csv')
    fs.forest(ax, rows, 'Late RMSE difference (\u00b0)', (-1.45, 0.3))
    ax.set_xticks([-1, -0.5, 0])

    # ---- C: bump-landmark discrepancy by speed
    fs.letter(fig, 11.2, 0.0, 'C')
    ax = fs.axes(fig, 12.2, ROW1_Y, 2.6, H)
    sp = ['discrepancy_rms_slow_deg', 'discrepancy_rms_mid_deg', 'discrepancy_rms_fast_deg']
    lo_c, hi_c = np.inf, -np.inf
    for k, (rule, lab) in enumerate(RULES[:5]):
        vals = np.array([ss.per_fly(a1, rule, m).to_numpy() for m in sp])
        mean = vals.mean(axis=1)
        sem = vals.std(axis=1, ddof=1) / np.sqrt(vals.shape[1])
        xs = np.arange(3) + (k - 2) * 0.11
        ax.errorbar(xs, mean, yerr=sem, fmt='none', ecolor=C[_key(rule)], elinewidth=0.8, capsize=1.6,
                    capthick=0.8, zorder=2)
        fs.rule_plot(ax, xs, mean, rule)
        lo_c, hi_c = min(lo_c, float((mean - sem).min())), max(hi_c, float((mean + sem).max()))
        for m, b_, mu, se in zip(sp, SPEED_BINS, mean, sem):
            sd.add('C', f'{rule}: {m}', b_, float(mu), sem=float(se), n_flies=vals.shape[1], source='a1_fly_level.csv')
    ax.set_xticks(range(3))
    ax.set_xticklabels(SPEED_BINS)
    ax.set(xlim=(-0.4, 2.4), ylim=(np.floor(lo_c - 0.2), np.ceil(hi_c + 0.2)), xlabel='Angular speed (' + fs.DEG_S + ')',
           ylabel='Bump\u2013landmark RMS (\u00b0)')

    # ---- D: final maps by target condition (compact 3-row x 2-col legend above D, shifted left)
    fs.letter(fig, 0.0, 5.15, 'D')
    ax = fs.axes(fig, 1.05, ROW2_Y, 3.55, H)
    lo_d, hi_d = np.inf, -np.inf
    rules_d = [r for r in RULES if r[0] != 'shuf_DA_k10']
    for k, (rule, lab) in enumerate(rules_d):
        for j, (cond, cl) in enumerate(CONDS):
            if a2[(a2['cond'] == cond) & (a2['rule'] == rule)].empty:
                continue
            m, lo, hi = ss.mean_ci(ss.per_fly(a2, rule, 'probe_rmse_t600', cond))
            x = j + (k - (len(rules_d) - 1) / 2) * 0.14
            ax.plot([x, x], [lo, hi], color=C[_key(rule)], lw=1.0, zorder=2)
            _pt(ax, [x], [m], rule)
            lo_d, hi_d = min(lo_d, lo), max(hi_d, hi)
            sd.add('D', f'{rule}: probe RMSE at 600 s', cl, m, ci_low=lo, ci_high=hi, source='a2_fly_level.csv')
    ax.set_xticks(range(len(CONDS)))
    ax.set_xticklabels([c for _, c in CONDS])
    ax.tick_params(axis='x', length=0)
    ax.set(xlim=(-0.5, len(CONDS) - 0.5), ylim=(np.floor(lo_d) - 0.2, np.ceil(hi_d) + 0.2),
           ylabel='Probe RMSE at 600 s (\u00b0)')
    fs.legend_row(ax, [fs.rule_handle(r, lab) for r, lab in RULES], x=-0.22, y=1.03, ncol=2,
                  handlelength=1.4, columnspacing=0.5, handletextpad=0.3, labelspacing=0.2)

    # ---- E: template sensitivity
    fs.letter(fig, 5.55, 5.15, 'E')
    ax = fs.axes(fig, 7.5, ROW2_Y, 2.25, H)
    t1 = ss.diff(a2, 'probe_rmse_late', 'DA_k10', 'fixed', 'tf')
    t2 = ss.diff(a2, 'probe_rmse_late', 'DA_k10', 'fixed', 'tfemp')
    t3 = ss.interaction(a2, 'probe_rmse_late', 'DA_k10', 'fixed', 'tf', 'tfemp')
    rows = [dict(label='TF, von Mises', mean=t1['mean'], lo=t1['ci_low'], hi=t1['ci_high'], color=C['DA_k10'],
                 marker='s', filled=False),
            dict(label='TF, empirical', mean=t2['mean'], lo=t2['ci_low'], hi=t2['ci_high'], color=C['DA_k10'],
                 marker='s', filled=False),
            dict(label='Difference', mean=t3['mean'], lo=t3['ci_low'], hi=t3['ci_high'], color=C['ink'],
                 marker='o', filled=True)]
    for name, r in (('TF von Mises: DA_k10 - Constant', t1), ('TF empirical: DA_k10 - Constant', t2),
                    ('(TF) - (TF empirical)', t3)):
        sd.add('E', name, 'late RMSE', r['mean'], ci_low=r['ci_low'], ci_high=r['ci_high'], n_negative=r['n_neg'],
               p_t=r['p_t'], source='a2_fly_level.csv')
    fs.forest(ax, rows, 'Late RMSE difference (\u00b0)', (-2.2, 0.45))
    ax.set_xticks([-2, -1, 0])

    # ---- F: Heading-uniform against DA_k10 (moved from former Fig. 5D)
    fs.letter(fig, 10.75, 5.15, 'F')
    ax = fs.axes(fig, 11.95, ROW2_Y, 2.15, H)
    uni = _series(a1, 'apsiuni_d1', 'DA_k10', 'clean')
    _draw_time(ax, uni, 'apsiuni_d1', True, '-', 1.0, sd, 'F', 'Heading-uniform - DA_k10', 'a1_fly_level.csv')
    late = ss.diff(a1, 'probe_rmse_late', 'apsiuni_d1', 'DA_k10')
    lo = min([r['ci_low'] for r in uni] + [late['ci_low']])
    hi = max([r['ci_high'] for r in uni] + [late['ci_high']])
    ylim = (np.floor(lo * 2) / 2 - 0.2, np.ceil(hi * 2) / 2 + 0.2)
    yt = np.arange(np.ceil(ylim[0] * 2) / 2, ylim[1] + 0.01, 0.5)
    fs.ref_h(ax, 0.0, lw=0.6)
    fs.log_ticks(ax, 'x', TIMES, lim=(47, 770))
    ax.set(ylim=ylim, yticks=yt, xlabel='Probe time (s)', ylabel='Heading-uniform \u2212 ' + fs.DA_K10 + ' (\u00b0)')
    axl = fs.axes(fig, 14.28, ROW2_Y, 0.52, H)
    fs.ref_h(axl, 0.0, lw=0.6)
    key = _key('apsiuni_d1')
    axl.plot([0, 0], [late['ci_low'], late['ci_high']], color=C[key], lw=1.0, zorder=2)
    axl.plot([0], [late['mean']], ls='none', marker=fs.RULE_STYLE[key]['marker'], ms=fs.RULE_STYLE[key]['ms'],
             color=C[key], mfc='white', mec=C[key], mew=0.9, zorder=4)
    axl.set(xlim=(-0.6, 0.6), ylim=ylim, xticks=[0])
    axl.set_xticklabels(['Late'])
    axl.tick_params(axis='x', length=0)
    fs.hide_y(axl)
    fs.break_marks(ax, 'right')
    fs.break_marks(axl, 'left')
    sd.add('F', 'Heading-uniform - DA_k10, late RMSE', 'late', late['mean'], ci_low=late['ci_low'],
           ci_high=late['ci_high'], n_uniform_better=late['n_neg'], p_t=late['p_t'], source='a1_fly_level.csv')

    fs.qa(fig, STEM)
    paths = fs.save(fig, STEM, outdir, formats)
    sd.write(Path(outdir).parent / 'source_data' / f'{STEM}_source_data.csv')
    return paths


if __name__ == '__main__':
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument('--supp-root', default=None, help='supplementary results root (default data/mechanistic_controls)')
    a = ap.parse_args()
    ss.set_root(a.supp_root)
    make()
#!/usr/bin/env python3
"""Figure 5. The time course of allocation shapes map formation and the states recorded by the synapses.
(Numbering and labels revised 2026-10-29 to match the manuscript; formerly Figure 6).

Data: <supp-root>/analysis/a1/a1_fly_level.csv (heading-wise allocation suite) and
      <supp-root>/analysis/a2/a2_fly_level.csv (learning-target manipulations); 600-s runs at s = 0.037.
Layout: 1 row x 3 columns (A | B | C); former panel D (Heading-uniform - DA_k10) moved to Supplementary Fig. 5F.
  A  DA_k10 - Heading-matched (1 deg) at 60-600 s with the regular target and under teacher forcing (TF), and
     DA_k10 - bin-shuffled gate (regular target)
  B  late-RMSE difference DA_k10 - Constant with the regular target, phase forcing (PF), TF and the idealized heading reference current; grey lines join the same fly
  C  DA_k10 - Constant at 60-600 s with the regular target and under TF
Points, means over eight flies (four starts averaged per fly); bars, 95% fly-level bootstrap CIs.
<supp-root> is data/mechanistic_controls unless --supp-root or HD_SUPP_ROOT is given.  No simulation is run.
"""
import argparse
import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parent))

import numpy as np
from matplotlib.lines import Line2D

import figstyle as fs
import supp_sources as ss

STEM = 'Fig5'
C = fs.C
TIMES = [60, 120, 300, 600]
CONDS = [('clean', 'Regular'), ('pf', 'PF'), ('tf', 'TF'), ('ref4', 'Ideal ref.')]
LS_TF, LS_SH = (0, (3, 1.5)), (0, (1.2, 1.2))
ROW_Y, ROW_H = 1.15, 3.0
FIG_H = 5.05


def _key(rule):
    return fs._KEY.get(rule, rule)


def _series(df, b, a, cond):
    return [ss.diff(df, f'probe_rmse_t{t}', b, a, cond) for t in TIMES]


def _draw(ax, rs, rule, filled, ls, xfac, sd, panel, name, source):
    key = _key(rule)
    st, col = fs.RULE_STYLE[key], C[key]
    xs = [t * xfac for t in TIMES]
    for x, r in zip(xs, rs):
        ax.plot([x, x], [r['ci_low'], r['ci_high']], color=col, lw=1.0, zorder=2, clip_on=False)
    ys = [r['mean'] for r in rs]
    ax.plot(xs, ys, color=col, ls=ls, lw=1.2, zorder=3, clip_on=False)
    ax.plot(xs, ys, ls='none', marker=st['marker'], ms=st['ms'], color=col, mfc=(st['mfc'] or col) if filled else 'white',
            mec=fs.edge_color(key), mew=st['mew'], zorder=4, clip_on=False)
    for t, r in zip(TIMES, rs):
        sd.add(panel, name, t, r['mean'], ci_low=r['ci_low'], ci_high=r['ci_high'], n=r['n'],
               n_negative=r['n_neg'], p_t=r['p_t'], p_wilcoxon=r['p_wilcoxon'], source=source)
    return ys


def _handle(rule, label, filled, ls):
    key = _key(rule)
    st, col = fs.RULE_STYLE[key], C[key]
    return Line2D([], [], color=col, ls=ls, lw=1.2, marker=st['marker'], ms=st['ms'],
                  mfc=(st['mfc'] or col) if filled else 'white', mec=fs.edge_color(key), mew=st['mew'], label=label)


def _time_axis(ax, ylim, yticks, ylabel):
    fs.ref_h(ax, 0.0, lw=0.6)
    fs.log_ticks(ax, 'x', TIMES, lim=(47, 770))
    ax.set(ylim=ylim, yticks=yticks, xlabel='Probe time (s)', ylabel=ylabel)


def make(outdir=fs.FIG_DIR, formats=fs.FORMATS):
    a1, a2 = ss.table('a1'), ss.table('a2')
    sd = fs.SourceData()
    fig = fs.new_fig_cm(FIG_H)

    # ---- A: DA_k10 against the heading-wise allocation (regular and TF) and the bin-shuffled gate
    fs.letter(fig, 0.0, 0.0, 'A')
    ax = fs.axes(fig, 1.35, ROW_Y, 3.35, ROW_H)
    s_reg = _draw(ax, _series(a1, 'DA_k10', 'apsi_DA_k10_d1', 'clean'), 'apsi_DA_k10_d1', True, '-', 0.93, sd, 'A',
                  'DA_k10 - Heading-matched, regular target', 'a1_fly_level.csv')
    s_tf = _draw(ax, _series(a2, 'DA_k10', 'apsi_DA_k10_d1', 'tf'), 'apsi_DA_k10_d1', False, LS_TF, 1.0, sd, 'A',
                 'DA_k10 - Heading-matched, teacher forcing', 'a2_fly_level.csv')
    s_sh = _draw(ax, _series(a1, 'DA_k10', 'shuf_DA_k10', 'clean'), 'shuf_DA_k10', True, LS_SH, 1.075, sd, 'A',
                 'DA_k10 - bin-shuffled gate, regular target', 'a1_fly_level.csv')
    _time_axis(ax, (-2.0, 0.5), [-2, -1.5, -1, -0.5, 0, 0.5], fs.DA_K10 + ' \u2212 control (\u00b0)')
    fs.legend_row(ax, [_handle('apsi_DA_k10_d1', fs.APSI, True, '-'),
                       _handle('apsi_DA_k10_d1', fs.APSI + ', TF', False, LS_TF),
                       _handle('shuf_DA_k10', 'Bin-shuffled', True, LS_SH)],
                  x=-0.37, y=1.04, ncol=2, handlelength=1.4, columnspacing=0.30, handletextpad=0.3)

    # ---- B: DA_k10 - Constant under the four target/reference conditions
    fs.letter(fig, 5.05, 0.0, 'B')
    ax = fs.axes(fig, 6.45, ROW_Y, 3.45, ROW_H)
    dd = {c: ss.diff(a2, 'probe_rmse_late', 'DA_k10', 'fixed', c) for c, _ in CONDS}
    flies = list(dd['clean']['d'].index)
    for f in flies:
        ax.plot(range(len(CONDS)), [dd[c]['d'][f] for c, _ in CONDS], color=C['band'], lw=0.5, zorder=1)
        ax.plot(range(len(CONDS)), [dd[c]['d'][f] for c, _ in CONDS], ls='none', marker='o', ms=2.2,
                color=C['ref'], zorder=1.5)
    fs.ref_h(ax, 0.0, lw=0.6)
    for k, (c, lab) in enumerate(CONDS):
        r = dd[c]
        ax.plot([k + 0.18] * 2, [r['ci_low'], r['ci_high']], color=C['DA_k10'], lw=1.2, zorder=3)
        ax.plot([k + 0.18], [r['mean']], ls='none', marker='s', ms=5.2, color=C['DA_k10'],
                mfc=C['DA_k10'] if c == 'clean' else 'white', mec=C['DA_k10'], mew=1.0, zorder=4)
        sd.add('B', f'DA_k10 - Constant, {lab}', 'late RMSE', r['mean'], ci_low=r['ci_low'], ci_high=r['ci_high'],
               n_DAk10_better=r['n_neg'], p_t=r['p_t'], source='a2_fly_level.csv')
        sd.add_many('B', f'DA_k10 - Constant, {lab}, per fly', flies, [r['d'][f] for f in flies], source='a2_fly_level.csv')
    for c in ('pf', 'tf', 'ref4'):
        it = ss.interaction(a2, 'probe_rmse_late', 'DA_k10', 'fixed', 'clean', c)
        sd.add('B', f'interaction regular - {c} (not drawn)', 'late RMSE', it['mean'], ci_low=it['ci_low'],
               ci_high=it['ci_high'], n_negative=it['n_neg'], p_t=it['p_t'], source='a2_fly_level.csv')
    lo = min(float(dd[c]['d'].min()) for c, _ in CONDS)
    ax.set(xlim=(-0.4, len(CONDS) - 0.45), xticks=range(len(CONDS)), ylim=(np.floor(lo) - 0.3, 0.5),
           ylabel='Late RMSE, ' + fs.DA_K10 + '\n\u2212 Constant (\u00b0)')
    ax.set_xticklabels([lab for _, lab in CONDS])
    ax.tick_params(axis='x', length=0)

    # ---- C: DA_k10 - Constant over time, regular target and TF
    fs.letter(fig, 10.25, 0.0, 'C')
    ax = fs.axes(fig, 11.4, ROW_Y, 3.35, ROW_H)
    reg = _series(a2, 'DA_k10', 'fixed', 'clean')
    tf = _series(a2, 'DA_k10', 'fixed', 'tf')
    _draw(ax, reg, 'DA_k10', True, '-', 0.96, sd, 'C', 'DA_k10 - Constant, regular target', 'a2_fly_level.csv')
    _draw(ax, tf, 'DA_k10', False, LS_TF, 1.04, sd, 'C', 'DA_k10 - Constant, teacher forcing', 'a2_fly_level.csv')
    shares = []
    for t, rr, rt in zip(TIMES, reg, tf):
        idx = rr['d'].index.intersection(rt['d'].index)
        share = ss.ratio_ci(rt['d'][idx].to_numpy(), rr['d'][idx].to_numpy())
        shares.append(share)
        sd.add('C', 'share of DA_k10 - Constant persisting under TF (not drawn)', t, share[0], ci_low=share[1],
               ci_high=share[2], source='a2_fly_level.csv')
    lo = min(r['ci_low'] for r in reg + tf)
    _time_axis(ax, (np.floor(lo * 2) / 2 - 0.2, 0.4), np.arange(np.ceil(np.floor(lo * 2) / 2 - 0.2), 0.01, 1.0),
               fs.DA_K10 + ' \u2212 Constant (\u00b0)')
    fs.legend_row(ax, [_handle('DA_k10', 'Regular target', True, '-'), _handle('DA_k10', 'TF', False, LS_TF)],
                  x=-0.05, y=1.04, handlelength=1.5, columnspacing=0.6)

    fs.qa(fig, STEM)
    paths = fs.save(fig, STEM, outdir, formats)
    sd.write(Path(outdir) / 'source_data' / f'{STEM}_source_data.csv')
    print('  A regular  :', ' '.join(f'{v:+.3f}' for v in s_reg))
    print('  A TF       :', ' '.join(f'{v:+.3f}' for v in s_tf))
    print('  A rearr.   :', ' '.join(f'{v:+.3f}' for v in s_sh))
    print('  C share TF :', ' '.join(f'{s[0]:.3f} [{s[1]:.2f},{s[2]:.2f}]' for s in shares))
    return paths


if __name__ == '__main__':
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument('--supp-root', default=None, help='supplementary results root (default data/mechanistic_controls)')
    ap.add_argument('--outdir', default=str(fs.FIG_DIR))
    ap.add_argument('--formats', nargs='+', default=list(fs.FORMATS))
    a = ap.parse_args()
    ss.set_root(a.supp_root)
    make(a.outdir, tuple(a.formats))

#!/usr/bin/env python3
"""Supplementary Figure 8. Cue validity and established-map maintenance under different plasticity rules.
(Numbering and labels revised 2026-10-29 to match the manuscript; formerly Supplementary Figure 6).

Data: data/cue_timing/main, data/cue_timing/acquired (contrasts.csv) for B-C (n = 8 fly trajectories);
      data/map_maintenance/summary.csv for D-F (n = 10 paired simulation seeds);
      data/examples/example_signals.npz for A (60 s of one recorded trajectory used to illustrate the
      3-s epoch ranking of the cue-information assay; Supplementary Methods S5).
The two assays are separate paradigms and are never compared statistically.  P1 paired tests are
recomputed exactly as before (bootstrap seed 303, exact Wilcoxon, Holm over 10 tests).
Layout revision 2026-10-20b: the text cards of the former panel A are replaced by a data-based design
illustration; the assay definitions are in Supplementary Table 1.
"""
import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parent))

import numpy as np
import pandas as pd
from matplotlib.lines import Line2D
from matplotlib.patches import Rectangle
from matplotlib.transforms import blended_transform_factory

import si_style as fs
import sources as src

STEM = 'S8_Fig'
C = fs.C
STRAT = ['Fixed', 'DA', 'Mean match', 'Shifted DA', 'Low fixed', 'No plasticity']
STRAT_TICK = ['Constant', 'DA', 'Mean-\nmatched', 'Shifted\nDA', 'Const.\n/3', 'No\nplast.']
STRAT_NAME = dict(zip(STRAT, ['Constant', 'DA', 'Mean-matched', 'Shifted DA', 'Constant/3', 'No plasticity']))
SC = {'Fixed': C['fixed'], 'DA': C['DA'], 'Mean match': C['mean'], 'Shifted DA': C['shift'], 'Low fixed': C['low'],
      'No plasticity': C['none']}
P03_RULE = {'DA': ('DA', C['DA'], 'o'), 'DA_k10': (fs.DA_K10, C['DA_k10'], 's'), 'speed': ('Bounded speed', C['vabs'], '^')}
STRAT_MARKER = {'Fixed': 'o', 'DA': 'o', 'Mean match': 'D', 'Shifted DA': 'v', 'Low fixed': '^',
                'No plasticity': 'x'}


def interaction_rows(con):
    out = {}
    for _, r in con[con.regime == 'interaction'].iterrows():
        rule = 'DA_k10' if 'DA_k10' in r.contrast else ('speed' if 'speed' in r.contrast else 'DA')
        out[rule] = r
    return out


def strip(ax, raw, sd, tag):
    jit = np.linspace(-0.25, 0.05, 10)
    for i, s in enumerate(STRAT):
        sub = raw[raw.strategy == s].sort_values('seed')
        ax.plot(i + jit, sub.rmse_deg, ls='none', marker=STRAT_MARKER[s], ms=4.7,
                mfc='white' if s in ('Fixed', 'Shifted DA') else SC[s], mec=SC[s], mew=0.9,
                zorder=3, clip_on=False)
        m, sdv = sub.rmse_deg.mean(), sub.rmse_deg.std(ddof=1)
        ax.plot([i + 0.14, i + 0.30], [m, m], color='black', lw=1.1, zorder=4)
        ax.plot([i + 0.22, i + 0.22], [m - sdv, m + sdv], color='black', lw=0.9, zorder=4)
        for seed, v in zip(sub.seed, sub.rmse_deg):
            sd.add(tag, s, int(seed), float(v), quantity='phase RMSE (deg), one simulation seed',
                   source='data/map_maintenance/summary.csv')
        sd.add(tag, s, 'mean', float(m), sd=float(sdv), n_seeds=len(sub), source='data/map_maintenance/summary.csv')
    ax.set_xlim(-0.5, len(STRAT) - 0.5)
    ax.set_xticks(range(len(STRAT)))
    ax.set_xticklabels(STRAT_TICK)
    ax.tick_params(axis='x', length=0)


def make(outdir=fs.FIG_DIR / 'si', formats=fs.FORMATS):
    con = {k: src.p0_3(k)[1] for k in ('main', 'acquired')}
    inter = {k: interaction_rows(v) for k, v in con.items()}
    raw = src.p1_seed_values()
    tests = src.p1_paired_tests(raw)
    sd = fs.SourceData()
    fig = fs.new_fig_cm(14.9)

    # ---- A: design of the cue-information assay, illustrated on 60 s of one recorded trajectory
    fs.letter(fig, 0.0, 0.0, 'A')
    ex = src.examples('signals')
    v = np.abs(ex['v10ms_300s'].astype(float))[:6000]
    t = (np.arange(len(v)) + 1) * 0.01
    ep = v.reshape(20, 300).mean(axis=1)                       # 3-s epochs (300 bins of 10 ms)
    fast = np.zeros(20, bool)
    fast[np.argsort(ep)[10:]] = True                           # faster half of the epochs
    x0, w = 1.75, 5.2
    for row, (lab, valid) in enumerate([('high-valid', fast), ('low-valid', ~fast)]):
        a = fs.axes(fig, x0, 0.45 + row * 0.42, w, 0.3)
        for k in range(20):
            a.add_patch(Rectangle((3 * k, 0), 3, 1, fc=C['DA'] if valid[k] else 'white', ec='#9A9A9A', lw=0.4))
        a.set(xlim=(0, 60), ylim=(0, 1))
        a.set_axis_off()
        fs.text_cm(fig, x0 - 0.08, 0.6 + row * 0.42, lab, ha='right', va='center')
    ax = fs.axes(fig, x0, 1.45, w, 2.0)
    for k in range(20):
        ax.add_patch(Rectangle((3 * k + 0.25, 0), 2.5, ep[k], fc='#4A4A4A' if fast[k] else '#C4C4C4', ec='none'))
    ax.set(xlim=(0, 60), ylim=(0, 1.08 * ep.max()), xticks=[0, 15, 30, 45, 60], xlabel='Time (s)',
           ylabel=r'Epoch mean $|v|$' + '\n(' + fs.DEG_S + ')')
    sd.add_many('A', '3-s epoch mean |v| (deg/s); first 60 s of fly f06, start 0 s', np.arange(20) * 3 + 1.5, ep,
                faster_half=list(fast.astype(int)), source='examples/example_signals.npz (illustration of the rule)')
    fs.text_cm(fig, x0 + w + 0.1, 0.6, r'B at +60$\degree$', ha='left', va='center', color=C['DA'])
    fs.text_cm(fig, x0 + w + 0.1, 1.02, r'B at $-$60$\degree$', ha='left', va='center', color=C['muted'])

    # ---- B: DA - Constant by timing of valid cue information
    fs.letter(fig, 8.0, 0.0, 'B')
    ax = fs.axes(fig, 9.25, 0.45, 3.0, 3.0)
    fs.ref_h(ax, 0, ls='-', lw=0.6)
    for setting, mk, ls, off, lab in [('main', 'o', '-', -0.06, 'Main setting'), ('acquired', 's', (0, (3, 1.5)), 0.06, 'Acquired map')]:
        ys = []
        for i, regime in enumerate(['high_valid', 'low_valid']):
            r = src.one(con[setting], regime=regime, contrast='DA \u2212 fixed')
            ax.plot([i + off] * 2, [r.ci_low, r.ci_high], color=C['DA'], lw=1.1, zorder=2)
            ys.append(float(r['mean']))
            sd.add('B', f'DA - fixed | {setting}', regime, float(r['mean']), ci_low=float(r.ci_low),
                   ci_high=float(r.ci_high), n=int(r.n), p_wilcoxon=float(r.p_wilcoxon),
                   source=f'{src.P03[setting]}/contrasts.csv')
        ax.plot([off, 1 + off], ys, color=C['DA'], lw=1.2, ls=ls, marker=mk, ms=5.1, zorder=3, label=lab,
                mfc=C['DA'] if setting == 'main' else 'white', mec=C['DA'], mew=1.0)
    ax.set_xticks([0, 1])
    ax.set_xticklabels(['high-valid', 'low-valid'])
    ax.tick_params(axis='x', length=0)
    ax.set(xlim=(-0.45, 1.45), ylim=(-3.5, 2.5), yticks=[-3, -2, -1, 0, 1, 2],
           ylabel='DA \u2212 Constant, B-map error (\u00b0)')
    ax.set_yticklabels([fs.signed(v, 0) for v in (-3, -2, -1, 0, 1, 2)])
    ax.legend(loc='upper left', bbox_to_anchor=(1.02, 1.0), handlelength=2.0, borderaxespad=0.0)

    # ---- C: information x turn-speed interactions
    fs.letter(fig, 0.0, 4.75, 'C')
    ax = fs.axes(fig, 2.5, 5.3, 4.4, 3.2)
    frows = []
    for setting, head in (('main', 'Main setting'), ('acquired', 'Acquired map')):
        for rule in ('DA', 'DA_k10', 'speed'):
            r = inter[setting][rule]
            lab, col, mk = P03_RULE[rule]
            frows.append(dict(label=lab, mean=float(r['mean']), lo=float(r.ci_low), hi=float(r.ci_high), color=col,
                              marker=mk, filled=setting == 'main', setting=setting, rule=rule))
            sd.add('C', f'{rule} | {setting}', 'interaction (deg)', float(r['mean']), ci_low=float(r.ci_low),
                   ci_high=float(r.ci_high), n=int(r.n), n_negative=int(r.n_neg), p_wilcoxon=float(r.p_wilcoxon),
                   holm_p=float(r.p_holm), source=f'{src.P03[setting]}/contrasts.csv')
    paired = []
    for rule in ('DA', 'DA_k10', 'speed'):
        for i, setting in enumerate(('main', 'acquired')):
            r = next(r.copy() for r in frows if r['setting'] == setting and r['rule'] == rule)
            r.update(dy=0.16 if i == 0 else -0.16, same_row=i > 0)
            paired.append(r)
    fs.forest(ax, paired, 'Interaction (\u00b0)', (-11, 1))
    fs.legend_row(ax, [fs.marker_handle('Main setting', filled=True), fs.marker_handle('Acquired map', filled=False)],
                  x=0.0, y=1.08, handlelength=0.6, columnspacing=0.8)
    ax.set_xticks([-10, -5, 0])
    ax.set_xticklabels([fs.MINUS + '10', fs.MINUS + '5', '0'])

    # ---- D: maintenance under visual-input noise (seed values) and visual-weight coverage
    fs.letter(fig, 8.0, 4.75, 'D')
    vis = raw[raw.context == 'visual_noise']
    ax = fs.axes(fig, 9.25, 5.3, 5.5, 2.45)
    strip(ax, vis, sd, 'D')
    ax.set(ylim=(0, 9), yticks=[0, 3, 6, 9], ylabel='Phase RMSE (\u00b0)')
    for i, s in enumerate(STRAT):
        sub = vis[vis.strategy == s]
        cov, ncol = float(sub.final_coverage.mean()), int(sub.collapsed.sum())
        sd.add('D', s, 'final coverage (mean)', cov, n_collapsed=ncol, n_seeds=len(sub),
               source='data/map_maintenance/summary.csv')

    # ---- E: maintenance under synaptic-weight noise
    fs.letter(fig, 0.0, 9.75, 'E')
    wn = raw[raw.context == 'weight_noise']
    ax = fs.axes(fig, 1.35, 10.3, 5.5, 2.75)
    strip(ax, wn, sd, 'E')
    ax.set(ylim=(0, 4.5), yticks=[0, 1, 2, 3, 4], ylabel='Phase RMSE (\u00b0)')
    for s in STRAT:
        sub = wn[wn.strategy == s]
        sd.add('E', s, 'final coverage (mean)', float(sub.final_coverage.mean()), n_collapsed=int(sub.collapsed.sum()),
               source='data/map_maintenance/summary.csv')

    # ---- F: all ten pre-specified paired maintenance contrasts (one Holm family)
    fs.letter(fig, 8.0, 9.75, 'F')
    ax = fs.axes(fig, 10.3, 10.3, 4.4, 3.75)
    frows = []
    for ctx, head in (('visual_noise', 'Visual-input noise'), ('weight_noise', 'Weight noise')):
        for s in src.P1_CONTROLS:
            r = tests[(tests.context == ctx) & (tests.contrast == f'{s} \u2212 DA')].iloc[0]
            frows.append(dict(label=STRAT_NAME[s], mean=float(r.mean_deg), lo=float(r.ci_low), hi=float(r.ci_high),
                              color=SC[s], filled=ctx == 'visual_noise', context=ctx, strategy=s))
            sd.add('F', f'{s} - DA | {ctx}', 'RMSE difference (deg)', float(r.mean_deg), ci_low=float(r.ci_low),
                   ci_high=float(r.ci_high), n_seeds=int(r.n_sim_seeds), n_control_worse=int(r.n_control_worse),
                   p_wilcoxon=float(r.p_wilcoxon), holm_p=float(r.holm_p),
                   source='data/map_maintenance/summary.csv (recomputed; bootstrap seed 303)')
    paired = []
    for s in src.P1_CONTROLS:
        for i, ctx in enumerate(('visual_noise', 'weight_noise')):
            r = next(r.copy() for r in frows if r['context'] == ctx and r['strategy'] == s)
            r.update(dy=0.17 if i == 0 else -0.17, same_row=i > 0)
            paired.append(r)
    fs.forest(ax, paired, 'Control \u2212 DA (\u00b0)', (-3.0, 1.9), row_h=1.0)
    fs.legend_row(ax, [fs.marker_handle('Visual-input noise', filled=True),
                       fs.marker_handle('Weight noise', filled=False)],
                  x=1.0, y=1.08, loc='lower right', handlelength=0.6, columnspacing=0.8)
    ax.set_xticks([-3, -2, -1, 0, 1])
    ax.set_xticklabels([fs.MINUS + '3', fs.MINUS + '2', fs.MINUS + '1', '0', '1'])

    fs.qa(fig, STEM)
    paths = fs.save(fig, STEM, outdir, formats)
    sd.write(Path(outdir).parent / 'source_data' / f'{STEM}_source_data.csv')
    tests.to_csv(Path(outdir).parent / 'source_data' / f'{STEM}_P1_paired_tests.csv', index=False)
    return paths


if __name__ == '__main__':
    make()

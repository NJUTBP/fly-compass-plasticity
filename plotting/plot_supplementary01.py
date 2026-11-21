#!/usr/bin/env python3
"""Supplementary Figure 1. Calibration and validation of the P-EN path-integration pathway.
(Numbering and labels revised 2026-11-21 to match the refactored manuscript).

Data: data/path_integration.
Run: python plotting/plot_supplementary01.py
"""
import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parent))

import numpy as np
from matplotlib.patches import Rectangle

import si_style as fs
import sources as src

STEM = 'S1_Fig'
C = fs.C
GAIN_OK, ERR20_OK = (0.8, 1.2), 30.0   # prespecified acceptance criteria (Supplementary Methods S2)
# Blue distinguishes the linearized pathway only in this calibration figure;
# the calibrated and uncalibrated pathways retain the main-text green and grey.
PI_NAMES = {('orig_npy', 'raw'): ('Uncal.', C['pi_orig']), ('lin_x3_fast', 'raw'): ('Lin.', fs.BLUE),
            ('lin_x3_fast', 'cal'): ('Cal.', C['pi_cal'])}


def make(outdir=fs.FIG_DIR / 'si', formats=fs.FORMATS):
    sd = fs.SourceData()
    p1 = src.p0_1()
    fig = fs.new_fig_cm(11.2)
    # A: inverse-calibration lookup tables
    fs.letter(fig, 0.0, 0.0, 'A')
    ax = fs.axes(fig, 1.2, 1.1, 5.6, 3.6)
    for ctx, col in [('dark', C['pi_cal']), ('uniform 0.25', fs.ORANGE)]:
        cal = p1['calib'][ctx]
        v = np.asarray(cal['v_cmd'], float)
        for key, mk, face in [('speed_pos', 'o', col), ('speed_neg', 's', 'white')]:
            sp = np.abs(np.asarray(cal[key], float))
            ax.plot(v, sp, marker=mk, ms=4.8, mfc=face, mec=col, mew=0.9, color=col, lw=1.1,
                    ls='-' if ctx == 'dark' else (0, (4, 1.6)), clip_on=False,
                    markevery=(0, 2) if key == 'speed_pos' else (1, 2),
                    label=('Darkness' if ctx == 'dark' else 'Uniform') +
                    (r', $+v_\mathrm{c}$' if key == 'speed_pos' else r', $-v_\mathrm{c}$'))
            sd.add_many('A', f'{ctx} {key}', v, sp, quantity='mean bump speed (deg/s) at constant input',
                        source=f'data/path_integration/calib_lin_x3_fast_{ctx.replace(" ", "")}.json')
    ax.plot([0, 600], [0, 600], color=C['ref'], lw=fs.LW_REF, ls=(0, (3, 2)), zorder=0)
    ax.set(xlim=(-18, 618), ylim=(-18, 618), xticks=[0, 200, 400, 600], yticks=[0, 200, 400, 600],
           xlabel=r'Velocity input $v_\mathrm{c}$ (' + fs.DEG_S + ')', ylabel='Bump speed (' + fs.DEG_S + ')')
    ax.legend(loc='lower left', bbox_to_anchor=(0, 1.04), ncol=2, handlelength=1.8,
              columnspacing=0.8, borderaxespad=0.0)
    # B: uncalibrated gain of the screened P-EN pathway variants
    fs.letter(fig, 7.6, 0.0, 'B')
    ax = fs.axes(fig, 8.75, 1.1, 5.95, 3.6)
    g = p1['gain'].set_index('variant')
    cmds = [15, 30, 60, 90, 180, 360]
    for var in g.index:
        y = [float(g.loc[var, f'{c:.1f}']) for c in cmds]
        hi = {'orig_npy': (C['pi_orig'], 'Uncalibrated', 'o', (0, (3, 1.5))),
              'lin_x3_fast': (fs.BLUE, 'Linearized', 's', '-')}.get(var)
        ax.plot(cmds, y, color=hi[0] if hi else '#C8C8C8', lw=1.3 if hi else 0.8, zorder=3 if hi else 2,
                marker=hi[2] if hi else None, ms=5.0, ls=hi[3] if hi else '-',
                mfc='white' if hi else None, mew=1.0, label=hi[1] if hi else None, clip_on=False)
        sd.add_many('B', var, cmds, y, quantity='raw bump-speed gain', source='data/path_integration/gain_summary.csv')
    ax.plot([], [], color='#C8C8C8', lw=0.8, label='Other variants')
    fs.ref_h(ax, 1)
    ax.set(xlim=(0, 370), xticks=[0, 90, 180, 270, 360], ylim=(-0.05, 5.4), yticks=[0, 1, 2, 3, 4, 5],
           xlabel=r'Velocity input $v_\mathrm{c}$ (' + fs.DEG_S + ')', ylabel='Uncalibrated gain')
    ax.set_ylim(-0.18, 5.4)
    fs.legend_row(ax, ax.get_legend_handles_labels()[0], x=-0.04, handlelength=1.35, columnspacing=0.5,
                  handletextpad=0.3)
    # C: replay validation of every variant
    fs.letter(fig, 0.0, 5.65, 'C')
    ax = fs.axes(fig, 1.2, 6.1, 5.6, 3.6)
    b = p1['behavior']
    ax.add_patch(Rectangle((GAIN_OK[0], 0), GAIN_OK[1] - GAIN_OK[0], ERR20_OK,
                           facecolor=fs.blend(C['pi_cal'], 0.12), edgecolor=C['pi_cal'],
                           lw=0.7, ls=(0, (3, 2)), zorder=0))
    for r in b.itertuples():
        ok = bool(r.pass_gain) and bool(r.pass_err20)
        primary = (r.variant, r.cal) in PI_NAMES
        col = PI_NAMES[(r.variant, r.cal)][1] if primary else '#BDBDBD'
        mk = 's' if (r.variant, r.cal) == ('lin_x3_fast', 'raw') else 'o'
        ax.plot([r.local_gain], [r.err20], marker=mk, ls='none', ms=5.6 if primary else 4.4,
                mfc=col if ok or not primary else 'white', mec=col, mew=1.0, zorder=4 if primary else 3,
                clip_on=False)
        sd.add('C', f'{r.variant} {r.cal}', float(r.local_gain), float(r.err20), x_quantity='median local gain',
               y_quantity='median |20-s endpoint error| (deg)', passes=ok, n_windows=int(r.n),
               source='data/path_integration/behavior_summary.csv')
    cal_row = src.one(b, variant='lin_x3_fast', cal='cal')
    base_row = src.one(b, variant='orig_npy', cal='raw')
    lin_row = src.one(b, variant='lin_x3_fast', cal='raw')
    ax.annotate('Calibrated', (cal_row.local_gain, cal_row.err20), xytext=(7, 0), textcoords='offset points',
                va='center', color=C['pi_cal'])
    ax.annotate('Uncalibrated', (base_row.local_gain, base_row.err20), xytext=(6, 0), textcoords='offset points',
                va='center', color=C['pi_orig'])
    ax.annotate('Linearized', (lin_row.local_gain, lin_row.err20), xytext=(-7, -3), textcoords='offset points',
                ha='right', va='top', color=fs.BLUE)
    ax.set(xlim=(-0.08, 2.65), ylim=(-4, 115), xticks=[0, 0.5, 1, 1.5, 2, 2.5], yticks=[0, 25, 50, 75, 100],
           xlabel='Median local gain', ylabel='Median error at 20 s (\u00b0)')
    # D: median displacement RMSE and local gain of the three pathways
    fs.letter(fig, 7.6, 5.65, 'D')
    beh = b.set_index(['variant', 'cal'])
    conds = list(PI_NAMES)
    x = np.arange(3)
    for x0, key, ylab, ylim, ticks in [(8.75, 'rmse', 'Median RMSE (\u00b0)', (0, 100), [0, 25, 50, 75, 100]),
                                       (12.3, 'local_gain', 'Median local gain', (0, 2.6), [0, 1, 2])]:
        ax = fs.axes(fig, x0, 6.1, 2.4, 3.6)
        vals = [float(beh.loc[c, key]) for c in conds]
        if key == 'local_gain':
            ax.axhspan(*GAIN_OK, color=fs.blend(C['pi_cal'], 0.12), lw=0, zorder=0)
            fs.ref_h(ax, 1.0)
        for xi, v, c in zip(x, vals, conds):
            col = PI_NAMES[c][1]
            face = 'white' if c == ('orig_npy', 'raw') else fs.blend(col, 0.20) if c == ('lin_x3_fast', 'raw') else col
            ax.bar(xi, v, width=0.62, color=face,
                   edgecolor=col, linewidth=0.9, hatch='//' if c == ('lin_x3_fast', 'raw') else None, zorder=2)
        ax.set(xlim=(-0.6, 2.6), ylim=ylim, yticks=ticks, xticks=x, ylabel=ylab)
        ax.set_xticklabels([PI_NAMES[c][0] for c in conds])
        for c, v in zip(conds, vals):
            sd.add('D', f'{c[0]} {c[1]}', key, v, statistic='median over 32 windows (8 flies x 4)',
                   n_windows=int(beh.loc[c, 'n']), source='data/path_integration/behavior_summary.csv')
    fs.qa(fig, STEM)
    paths = fs.save(fig, STEM, outdir, formats)
    sd.write(Path(outdir).parent / 'source_data' / f'{STEM}_source_data.csv')
    return paths


if __name__ == '__main__':
    make()

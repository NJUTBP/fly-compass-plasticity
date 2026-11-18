#!/usr/bin/env python3
"""Supplementary Figure 9. Cue timing determines the effect of movement-gated learning.
(Numbering and labels revised 2026-10-29 to match the manuscript; formerly Supplementary Figure 7).

Data: data/cue_timing/main and data/cue_timing/acquired.
Run: python plotting/plot_supplementary09.py
"""
import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parent))

import numpy as np
import pandas as pd
from matplotlib.lines import Line2D

import si_style as fs
import sources as src

STEM = 'S9_Fig'
C = fs.C


def make(outdir=fs.FIG_DIR / 'si', formats=fs.FORMATS):
    sd = fs.SourceData()
    fig = fs.new_fig_cm(6.0)
    series = [('DA', 'DA', C['DA'], 'o'), ('DA_k10', fs.DA_K10, C['DA_k10'], 's'), ('speed', 'Bounded speed', C['vabs'], '^'),
              ('DA_shift_mean', 'Shifted DA', C['shift'], 'v'), ('oracle', 'Oracle', C['none'], 'D')]
    names = {'all_valid': 'all-valid', 'blur': 'blurred', 'high_valid': 'high-valid', 'low_valid': 'low-valid'}
    for letter, setting, regimes, lx, ax_x, w in [('A', 'main', ['all_valid', 'blur', 'high_valid', 'low_valid'], 0.0, 1.3, 6.3),
                                                  ('B', 'acquired', ['high_valid', 'low_valid'], 8.05, 9.15, 5.55)]:
        _, con = src.p0_3(setting)
        fs.letter(fig, lx, 0.75, letter)
        ax = fs.axes(fig, ax_x, 1.25, w, 3.6)
        fs.ref_h(ax, 0, ls='-', lw=0.6)
        for k, (rule, lab, col, mk) in enumerate(series):
            off = (k - 2) * 0.13
            for i, reg in enumerate(regimes):
                sub = con[(con.regime == reg) & (con.contrast == f'{rule} \u2212 fixed')]
                if len(sub) != 1:
                    continue
                r = sub.iloc[0]
                ax.plot([i + off] * 2, [r.ci_low, r.ci_high], color=col, lw=1.1, solid_capstyle='butt', zorder=2)
                ax.plot([i + off], [r['mean']], marker=mk, ms=5.1, color=col,
                        mfc='white' if rule == 'DA_shift_mean' else col, mec=col, mew=1.0, ls='none', zorder=3)
                sd.add(letter, f'{rule} - fixed | {setting}', reg, float(r['mean']), ci_low=float(r.ci_low),
                       ci_high=float(r.ci_high), n=int(r.n), p_wilcoxon=float(r.p_wilcoxon),
                       p_holm=float(r.p_holm) if pd.notna(r.p_holm) else float('nan'),
                       source=f'{src.P03[setting]}/contrasts.csv')
        ax.set_xticks(range(len(regimes)))
        ax.set_xticklabels([names[x] for x in regimes])
        ax.tick_params(axis='x', length=0)
        ax.set(xlim=(-0.5, len(regimes) - 0.5), ylim=(-11.5, 6), yticks=[-10, -5, 0, 5])
        ax.set_yticklabels([fs.signed(v, 0) for v in (-10, -5, 0, 5)])
        if letter == 'A':
            ax.set_ylabel('Cue-B target RMSE\ndifference from Constant (\u00b0)')
        ax.set_title('Main setting' if setting == 'main' else 'Acquired map', fontsize=fs.FS, pad=3)
    h = [Line2D([], [], marker=mk, color=col, ls='none', ms=5.1,
                mfc='white' if rule == 'DA_shift_mean' else col, mec=col, mew=1.0, label=lab)
         for rule, lab, col, mk in series]
    fig.legend(handles=h, loc='upper center', bbox_to_anchor=(0.53, 0.98), ncol=len(h), frameon=False,
               handlelength=1.0, columnspacing=1.6, handletextpad=0.4)
    fs.qa(fig, STEM)
    paths = fs.save(fig, STEM, outdir, formats)
    sd.write(Path(outdir).parent / 'source_data' / f'{STEM}_source_data.csv')
    return paths


if __name__ == '__main__':
    make()

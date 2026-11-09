#!/usr/bin/env python3
"""Supplementary Figure 3. Learning-rate scans reveal differences in map acquisition.
(Numbering and labels revised 2026-10-29 to match the manuscript).

Data: data/map_formation/frontier_lowrate and data/map_formation/frontier.
Run: python plotting/plot_supplementary03.py
"""
import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parent))

import numpy as np
import pandas as pd

import si_style as fs
import sources as src

STEM = 'S3_Fig'
C = fs.C


def make(outdir=fs.FIG_DIR / 'si', formats=fs.FORMATS):
    sd = fs.SourceData()
    lo, _ = src.suite('frontier_lowrate')
    fr, _ = src.suite('frontier')
    rules = ['fixed', 'DA_k10', 'vabs']
    for r in rules:   # the two scans share s = 0.037037 and must agree there
        assert np.isclose(src.one(lo, rule=r, eta_scale=0.037037).probe_rmse_late,
                          src.one(fr, rule=r, eta_scale=0.037037).probe_rmse_late), r
    fig = fs.new_fig_cm(10.1)
    fs.letter(fig, 0.0, 0.0, 'A')
    ax = fs.axes(fig, 1.2, 1.3, 5.6, 3.25)
    for r in rules + ['DA_k10_s30']:
        parts = [fr[fr.rule == r]] if r == 'DA_k10_s30' else [lo[lo.rule == r], fr[(fr.rule == r) & (fr.eta_scale > 0.04)]]
        s = pd.concat(parts).sort_values('eta_scale')
        fs.rule_plot(ax, s.eta_scale, s.probe_rmse_late, 'shift' if r == 'DA_k10_s30' else r,
                     label=fs.DA_K10 + ' shifted 30 s' if r == 'DA_k10_s30' else fs.RULE_LABEL[r])
        sd.add_many('A', r, s.eta_scale, s.probe_rmse_late, quantity='late RMSE (120/300/600 s)',
                    source='data/map_formation/frontier_lowrate + data/map_formation/frontier rule_means.csv')
    fs.log_ticks(ax, 'x', [0.005, 0.05, 0.5, 3], ['0.005', '0.05', '0.5', '3'], lim=(0.0036, 3.6))
    fs.log_ticks(ax, 'y', [3, 5, 10, 20, 50], lim=(2.8, 60))
    ax.set(xlabel=r'Learning-rate scale $s$', ylabel='Late RMSE (\u00b0)')
    fig.legend(handles=ax.get_legend_handles_labels()[0], loc='upper left',
               bbox_to_anchor=(1.2 / 15.0, 0.99), ncol=4, handlelength=1.8, columnspacing=1.1,
               frameon=False)
    fs.window_bar(ax, 0.0041, 0.0556, label='low-rate scan')
    panels = [('B', 'probe_rmse_early', 'Early RMSE (\u00b0)', (7.6, 0.65, 8.75, 1.3)),
              ('C', 'probe_auc', 'Normalized AUC (\u00b0)', (0.0, 5.45, 1.2, 6.0)),
              ('D', 'formation_time_s', 'Time to 10\u00b0 (s)', (7.6, 5.45, 8.75, 6.0))]
    for letter, key, ylab, (lx, ly, axx, axy) in panels:
        fs.letter(fig, lx, ly, letter)
        ax = fs.axes(fig, axx, axy, 5.6 if letter != 'B' else 5.95, 3.15 if letter != 'B' else 3.25)
        for r in rules:
            s = lo[lo.rule == r].sort_values('eta_scale')
            fs.rule_plot(ax, s.eta_scale, s[key], r)
            sd.add_many(letter, r, s.eta_scale, s[key], quantity=key, source='data/map_formation/frontier_lowrate/rule_means.csv')
        fs.log_ticks(ax, 'x', [0.005, 0.01, 0.02, 0.05], lim=(0.0036, 0.065))
        values = lo[lo.rule.isin(rules)][key].to_numpy(float)
        span = float(values.max() - values.min())
        pad = max(0.12 * span, 0.03 * float(np.abs(values).max()))
        ax.set_ylim(float(values.min()) - pad, float(values.max()) + pad)
        ax.set(xlabel=r'Learning-rate scale $s$', ylabel=ylab)
    fs.qa(fig, STEM)
    paths = fs.save(fig, STEM, outdir, formats)
    sd.write(Path(outdir).parent / 'source_data' / f'{STEM}_source_data.csv')
    return paths


if __name__ == '__main__':
    make()

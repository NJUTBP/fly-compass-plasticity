#!/usr/bin/env python3
"""Figure 6. Fast movement-aligned gates minimize learned map distortion.
(Numbering and labels revised 2026-11-21 to match the refactored manuscript; Panel A dual-y-axis physical units).

Data: data/map_formation/kinetics (rule_means.csv, contrasts.csv); data/examples/example_signals.npz (panel A:
      budget-matched physical learning rates eta(t) of Constant, DA and DA_k10 alongside angular speed |v(t)|
      on the 300-s kinetics protocol for fly f06, start 0 s, s = 0.037).
Layout: row 1 = A (dual-axis physical signals) | B (gate time constants with instantaneous limits left of break);
        row 2 = C (temporal shifts) | D (paired effects).
All contrasts are exploratory and unadjusted.
"""
import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parent))

import numpy as np

import figstyle as fs
import sources as src

STEM = 'Fig6'
C = fs.C
WIN = (20.0, 32.0)
ROW1_Y, ROW1_H = 0.75, 2.64
ROW2_Y, ROW2_H = 5.4, 3.0
LS_FIXED = (0, (1.2, 1.2))
DA_SERIES = (['Dss', 'DA_k100', 'DA_k30', 'DA_k10', 'DA_k3', 'DA'],
             [0, 0.068, 0.23, 0.68, 2.3, 6.8], 'DA_k10', r'Dopamine-like ($\tau_{\mathrm{D}}$)', -0.35)
LP_SERIES = (['vabs', 'vabs_lp0.3', 'vabs_lp0.7', 'vabs_lp2.3', 'vabs_lp7'],
             [0, 0.3, 0.7, 2.3, 7], 'vabs', r'Low-pass speed ($\tau_{\mathrm{lp}}$)', 0.35)


def timescale_merged(fig, rm, fixed, yl, sd, tag='B', x_inst=8.65):
    axi = fs.axes(fig, x_inst, ROW1_Y, 0.58, ROW1_H)
    ax = fs.axes(fig, x_inst + 0.85, ROW1_Y, 5.22, ROW1_H)
    handles = []
    for z, (rules, taus, rule, label, x_i) in enumerate((DA_SERIES, LP_SERIES), start=3):
        st = fs.RULE_STYLE[rule]
        vals = [float(rm.loc[r, 'probe_rmse_late']) for r in rules]
        axi.plot([x_i], [vals[0]], marker=st['marker'], ms=st['ms'], color=C[rule], mec=fs.edge_color(rule),
                 ls='none', clip_on=False, zorder=z)
        fs.rule_plot(ax, taus[1:], vals[1:], rule, zorder=z)
        handles.append(fs.rule_handle(rule, label))
        for r, t, v in zip(rules, taus, vals):
            sd.add(tag, r, 'instant' if t == 0 else f'{t:g}', v, quantity='late RMSE, mean of 120/300-s probes',
                   source='data/map_formation/kinetics/rule_means.csv')
    for a in (axi, ax):
        fs.ref_h(a, fixed, color=C['fixed'], ls=LS_FIXED, lw=0.9)
        a.set_ylim(*yl)
    axi.set(xlim=(-1, 1), xticks=[0], yticks=np.arange(np.ceil(yl[0]), yl[1] + 0.01, 1),
            ylabel='Late RMSE (\u00b0)')
    axi.set_xticklabels(['inst.'])
    fs.log_ticks(ax, 'x', [0.1, 0.3, 1, 3, 10], lim=(0.068 / 1.6, 11.5))
    fs.hide_y(ax)
    ax.set_xlabel(r'Gate time constant $\tau$ (s)')
    fs.break_marks(axi, 'right')
    fs.break_marks(ax, 'left')
    fs.end_label(ax, fixed, 'Constant', color=C['fixed'], x=1.0, dx=-1, va='bottom', ha='right')
    fs.legend_row(axi, handles, x=0.0, y=1.03, handlelength=1.7, columnspacing=0.8)


def make(outdir=fs.FIG_DIR, formats=fs.FORMATS):
    rm, ct = src.suite('kinetics')
    rm = rm.set_index('rule')
    fixed = float(rm.loc['fixed', 'probe_rmse_late'])
    sd = fs.SourceData()
    fig = fs.new_fig_cm(9.4)
    bc_rules = DA_SERIES[0] + LP_SERIES[0]
    bc = [float(rm.loc[r, 'probe_rmse_late']) for r in bc_rules] + [fixed]
    yl = (float(np.floor((min(bc) - 0.25) * 2) / 2), float(np.ceil((max(bc) + 0.25) * 2) / 2))

    # ---- A: dual-y-axis comparison of budget-matched physical learning rates eta(t) and angular speed |v(t)|
    fs.letter(fig, 0.0, 0.0, 'A')
    ex = src.examples('signals')
    v_abs = np.abs(ex['v10ms_300s'].astype(float))
    t = (np.arange(len(v_abs)) + 1) * 0.01
    m = (t > WIN[0]) & (t <= WIN[1])
    t_seg = t[m]
    v_seg = v_abs[m]

    # Prefer 300-s kinetics-suite eta if present in example_signals.npz; otherwise fall back to 600-s eta
    prefix = 'eta10ms_300s_' if 'eta10ms_300s_DA_k10' in ex else 'eta10ms_'
    eta_const = ex[f'{prefix}fixed'].astype(float)[m] * 1e3
    eta_da = ex[f'{prefix}DA'].astype(float)[m] * 1e3
    eta_dak10 = ex[f'{prefix}DA_k10'].astype(float)[m] * 1e3

    ax = fs.axes(fig, 1.15, ROW1_Y, 4.90, ROW1_H)
    axr = ax.twinx()

    # Right axis: true angular speed |v(t)| in deg/s (shaded background silhouette + thin contour)
    v_fill_col = '#E3E3E3'
    v_line_col = '#9E9E9E'
    axr.fill_between(t_seg, 0, v_seg, color=v_fill_col, lw=0, zorder=1)
    axr.plot(t_seg, v_seg, color=v_line_col, lw=0.55, zorder=2)
    axr.set(xlim=WIN, ylim=(0, 300), yticks=[0, 150, 300])
    axr.spines['top'].set_visible(False)
    axr.spines['left'].set_visible(False)
    axr.spines['bottom'].set_visible(False)
    axr.spines['right'].set_visible(True)
    axr.spines['right'].set_linewidth(fs.LW_AX)
    axr.spines['right'].set_color(C['muted'])
    axr.tick_params(axis='y', colors=C['muted'], length=2.6, width=fs.LW_AX, labelsize=fs.FS)
    axr.set_ylabel(r'$|v|$ (' + fs.DEG_S + ')', color=C['muted'], labelpad=2)

    # Left axis (drawn in front of right axis): physical learning rates eta(t) in 10^-3 s^-1
    ax.set_zorder(axr.get_zorder() + 1)
    ax.patch.set_visible(False)
    ax.plot(t_seg, eta_const, color=C['fixed'], ls=LS_FIXED, lw=1.1, zorder=3)
    ax.plot(t_seg, eta_da, color=C['DA'], ls=(0, (3.2, 1.5)), lw=1.35, zorder=4)
    ax.plot(t_seg, eta_dak10, color=C['DA_k10'], ls='-', lw=1.45, zorder=5)
    ax.set(xlim=WIN, ylim=(0, 3.6), yticks=[0, 1, 2, 3], xticks=np.arange(WIN[0], WIN[1] + 0.1, 4),
           xlabel='Time (s)', ylabel=r'$\eta$ ($10^{-3}$ s$^{-1}$)')

    fs.legend_row(ax, [fs.line_handle('Constant', C['fixed'], LS_FIXED, 1.1),
                       fs.line_handle('DA', C['DA'], (0, (3.2, 1.5)), 1.35),
                       fs.line_handle(fs.DA_K10, C['DA_k10'], '-', 1.45),
                       fs.patch_handle(fs.VABS, facecolor=v_fill_col, edgecolor=v_line_col, linewidth=0.55)],
                  x=-0.04, y=1.04, handlelength=1.35, columnspacing=0.65, handletextpad=0.3)

    sd.add_many('A', 'eta(t) Constant (10^-3 s^-1), 10-ms bin means', t_seg, eta_const, source='example_signals.npz')
    sd.add_many('A', 'eta(t) DA (10^-3 s^-1), 10-ms bin means', t_seg, eta_da, source='example_signals.npz')
    sd.add_many('A', 'eta(t) DA_k10 (10^-3 s^-1), 10-ms bin means', t_seg, eta_dak10, source='example_signals.npz')
    sd.add_many('A', 'angular speed |v(t)| (deg/s), 10-ms bin means', t_seg, v_seg, source='example_signals.npz')

    # ---- B: time constants of dopamine-like and low-pass speed gates
    fs.letter(fig, 7.45, 0.0, 'B')
    timescale_merged(fig, rm, fixed, yl, sd, 'B', 8.65)

    # ---- C: shifting the DA_k10 gate relative to movement
    fs.letter(fig, 0.0, 4.75, 'C')
    ax = fs.axes(fig, 1.15, ROW2_Y, 4.75, ROW2_H)
    ax2 = fs.axes(fig, 6.1, ROW2_Y, 0.45, ROW2_H)
    shifts = {'DA_k10_s-1': -1.0, 'DA_k10_s-0.5': -0.5, 'DA_k10': 0.0, 'DA_k10_s0.5': 0.5, 'DA_k10_s1': 1.0,
              'DA_k10_s2': 2.0, 'DA_k10_s5': 5.0}
    pts = sorted((x, float(rm.loc[k, 'probe_rmse_late']), k) for k, x in shifts.items())
    ax.plot([p[0] for p in pts], [p[1] for p in pts], color=C['band'], lw=0.9, zorder=2)
    for x, y, k in pts:
        if x == 0:
            ax.plot([x], [y], marker='s', ls='none', ms=5.2, color=C['DA_k10'], zorder=3)
        else:
            ax.plot([x], [y], marker='v', ls='none', ms=5.6, mfc=C['shift'] if x > 0 else 'white', mec=C['shift'],
                    mew=1.1, zorder=3)
        sd.add('C', k, x, y, quantity='late RMSE', source='data/map_formation/kinetics/rule_means.csv')
    y30 = float(rm.loc['DA_k10_s30', 'probe_rmse_late'])
    ax2.plot([30], [y30], marker='v', ls='none', ms=5.6, color=C['shift'], mew=1.1, zorder=3, clip_on=False)
    sd.add('C', 'DA_k10_s30', 30, y30, quantity='late RMSE', source='data/map_formation/kinetics/rule_means.csv')
    allv = [p[1] for p in pts] + [y30, fixed]
    yd = (float(np.floor(min(allv) - 0.4)), float(np.ceil(max(allv) + 0.3)))
    for a in (ax, ax2):
        fs.ref_h(a, fixed, color=C['fixed'], ls=LS_FIXED, lw=0.9)
        a.set_ylim(*yd)
    fs.ref_v(ax, 0, lw=0.5)
    ax.set(xlim=(-1.4, 5.5), xticks=[-1, 0, 1, 2, 5], yticks=np.arange(yd[0], yd[1] + 0.1, 1),
           xlabel='Gate shift (s)', ylabel='Late RMSE (\u00b0)')
    ax.set_xticklabels([fs.MINUS + '1', '0', '1', '2', '5'])
    ax2.set(xlim=(27, 33), xticks=[30])
    fs.hide_y(ax2)
    fs.break_marks(ax, 'right')
    fs.break_marks(ax2, 'left')
    leg = ax.legend(handles=[fs.marker_handle('Aligned', 's', C['DA_k10'], True, ms=5.2),
                             fs.marker_handle('Delayed', 'v', C['shift'], True, ms=5.6),
                             fs.marker_handle('Advanced', 'v', C['shift'], False, ms=5.6),
                             fs.line_handle('Constant', C['fixed'], LS_FIXED, 0.9)],
                    loc='lower right', bbox_to_anchor=(1.0, 0.0), handlelength=1.6, labelspacing=0.2,
                    borderaxespad=0.15)
    leg.set_zorder(10)

    # ---- D: paired effects vs Constant (exploratory, unadjusted)
    fs.letter(fig, 7.2, 4.75, 'D')
    ax = fs.axes(fig, 10.45, ROW2_Y, 4.3, ROW2_H)
    spec = [('DA', 'DA', 'DA', 'DA'), ('DA_k10', fs.DA_K10, 'DA_k10', 'DA_k10'),
            ('DA_k100', fs.DA_K100, 'DA_k10', 'DA_k100'), ('vabs', fs.SPEED, 'vabs', 'vabs'),
            ('vabs_lp0.3', 'Speed, low-pass 0.3 s', 'vabs', 'vabs'), ('move10', 'Binary movement', None, 'other'),
            ('v2', r'$v^2$', None, 'other')]
    frows = []
    for rule, lab, style, ckey in spec:
        r = src.one(ct, metric='probe_rmse_late', contrast=f'{rule} \u2212 fixed')
        st = fs.RULE_STYLE[style] if style else dict(marker='D', ms=4.6)
        frows.append(dict(label=lab, mean=float(r['mean']), lo=float(r.ci_low), hi=float(r.ci_high),
                          color=C[ckey], marker=st['marker'], ms=st['ms']))
        sd.add('D', f'{rule} - fixed', 'late RMSE difference', float(r['mean']), ci_low=float(r.ci_low),
               ci_high=float(r.ci_high), n=int(r.n), n_favor_gate=int(r.n_neg), p_t=float(r.p_t),
               family='exploratory (not multiplicity-adjusted)', source='data/map_formation/kinetics/contrasts.csv')
    fs.forest(ax, frows, 'Late RMSE difference (\u00b0)', (-3.7, 0.3))
    ax.set_xticks([-3, -2, -1, 0])
    ax.set_xticklabels([fs.MINUS + '3', fs.MINUS + '2', fs.MINUS + '1', '0'])

    fs.qa(fig, STEM)
    paths = fs.save(fig, STEM, outdir, formats)
    sd.write(Path(outdir) / 'source_data' / f'{STEM}_source_data.csv')
    return paths


if __name__ == '__main__':
    make()
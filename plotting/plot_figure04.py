#!/usr/bin/env python3
"""Figure 4. Movement gating reduces dwell-induced compression of the learned map.
(Numbering and labels revised 2026-11-21 to match the refactored manuscript).

  A  hand-drawn mechanism schematic (plotting/assets/Fig4A.pdf, updated with mu and psi_hat axis symbols)
  B  synaptic map residual r_j = wrap(phi_j - theta_j - delta_bar_syn) of every visual channel in one run
     (fly f06, start 0 s) under Constant, RU-matched and DA_k10, with the normalized occupancy o_j and the
     dwell component of Constant.
     Data: data/dwell_geometry/example_<tag>.npz (experiments/dwell_geometry.py analyze), default tag: local
  C  occupancy-weighted map slope S_bar_occ per fly trajectory: Constant, RU-matched, Heading-matched (1 deg) and DA_k10
  D  fly-paired late-RMSE difference Heading-matched - DA_k10 against the heading-bin width, with RU-matched - DA_k10,
     Constant - DA_k10 and the bin-shuffled gate (DA_k10 permuted within 1 deg x 60 s cells) as references
  E  first-order dwell (filled) and bump-landmark (open) components: means over flies, 95% fly-level bootstrap CIs;
     Heading-uniform: every visited 1-deg heading bin receives the same nominal opportunity
     Data for C-E: <supp-root>/heading_allocation/fly_level.csv (heading-wise allocation suite, 600 s, s = 0.037)
<supp-root> is data/mechanistic_controls unless --supp-root or HD_SUPP_ROOT is given.  No simulation is run.

  python plotting/plot_figure04.py local --supp-root data/mechanistic_controls
"""
import matplotlib.transforms as mtransforms
import argparse
import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parent))

import numpy as np
from matplotlib.lines import Line2D

import figstyle as fs
import supp_sources as ss
from pdf_panels import add_pdf_panel, pdf_panel_height, save_with_pdf_panels

STEM = 'Fig4'
C = fs.C
RES = Path(__file__).resolve().parents[1] / 'data' / 'dwell_geometry'
RULES_B = [('fixed', 'Constant'), ('alloc_DA_k10', 'RU-matched'), ('DA_k10', fs.DA_K10)]
RULES_C = [('fixed', 'Constant'), ('alloc_DA_k10', 'RU-matched'), ('apsi_DA_k10_d1', fs.APSI), ('DA_k10', fs.DA_K10)]
RULES_E = [('fixed', 'Constant'), ('alloc_DA_k10', 'RU-matched'), ('apsi_DA_k10_d1', fs.APSI), ('shuf_DA_k10', 'Bin-shuffled'),
           ('DA_k10', fs.DA_K10), ('apsiuni_d1', 'Heading-uniform')]
DPSI = [0.5, 1.0, 2.0, 5.625, 11.25, 22.5]
DPSI_LABELS = ['0.5', '1', '2', '5.6', '', '22.5']   # 11.25 deg: tick only (caption lists all widths)
A_X, A_Y, A_W = 0.35, 0.40, 14.45
A_H = A_Y + pdf_panel_height('Fig4A.pdf', A_W) + 0.25
YB = A_H + 0.3                    # panel B, same geometry as the previous version
YC = YB + 5.25                    # panel letters of the bottom row
YAX, H = YC + 0.95, 3.0           # bottom-row axes
D_SHIFT_CM = 0.25                 # keep C and D comfortably separated
FIG_H = YAX + H + 1.85


def _key(rule):
    return fs._KEY.get(rule, rule)


def _pt(ax, xs, ys, rule, filled=True, ms=None, z=4):
    st = fs.RULE_STYLE[_key(rule)]
    col = C[_key(rule)]
    face = (st['mfc'] or col) if filled else 'white'
    return ax.plot(xs, ys, ls='none', marker=st['marker'], ms=ms or st['ms'], color=col, mfc=face,
                   mec=fs.edge_color(rule), mew=st['mew'], zorder=z, clip_on=False)


def _panel_b(fig, sd, tag, placeholder):
    x0, w = 1.50, 13.25
    fs.letter(fig, 0.0, YB, 'B')
    f = RES / f'example_{tag}.npz'
    if not f.exists():
        if not placeholder:
            raise FileNotFoundError(f'{f} is required for panel B (experiments/dwell_geometry.py analyze)')
        ax = fs.axes(fig, x0, YB + 0.6, w, 3.65, frame=True)
        for sp in ax.spines.values():
            sp.set_linestyle((0, (3, 2)))
            sp.set_edgecolor(C['ref'])
        ax.set_xticks([])
        ax.set_yticks([])
        ax.text(0.5, 0.5, f'Panel B: drawn from data/dwell_geometry/example_{tag}.npz', transform=ax.transAxes,
                ha='center', va='center', color=C['muted'])
        return
    ex = np.load(f)
    th = np.arange(1, 65) * 360 / 64
    axo = fs.axes(fig, x0, YB + 0.6, w, 0.7)
    occ = ex['occ'] / ex['occ'].max()
    axo.fill_between(th, 0, occ, color='#C8C8C8', lw=0, step='mid')
    axo.set(xlim=(0, 360), ylim=(0, 1.05))
    fs.hide_x(axo)
    fs.hide_y(axo)
    fs.text_cm(fig, x0 - 0.10, YB + 0.95, 'Occupancy,\n' + r'$o_j$', ha='right', va='center', linespacing=0.95)
    sd.add_many('B', 'heading occupancy per channel (relative to max)', th, occ, source=f'example_{tag}.npz')
    ax = fs.axes(fig, x0, YB + 1.45, w, 2.8)
    fs.ref_h(ax, 0, ls='-', lw=0.6)
    curves = []
    for (rule, lab), every in zip(RULES_B, ((0, 6), (2, 6), (4, 6))):
        if rule in ex.files:
            r = np.degrees(ex[rule][0])
            curves.append(r)
            fs.rule_plot(ax, th, r, rule, markevery=every, zorder={'fixed': 3, 'alloc_DA_k10': 4, 'DA_k10': 5}[rule])
            sd.add_many('B', f'{rule}: learned residual (deg)', th, r, source=f'example_{tag}.npz')
    handles = [fs.rule_handle(rule, lab) for rule, lab in RULES_B if rule in ex.files]
    if 'fixed' in ex.files:
        b = np.degrees(ex['fixed'][2])
        curves.append(b)
        ax.plot(th, b, color=C['ink'], lw=1.0, ls=(0, (3, 1.5)), zorder=2)
        handles.append(fs.line_handle('Constant, dwell component', C['ink'], (0, (3, 1.5)), 1.0))
        sd.add_many('B', 'fixed: residual predicted from heading samples only (deg)', th, b,
                    source=f'example_{tag}.npz')
    top = float(np.ceil(max(np.abs(c).max() for c in curves) / 5) * 5)
    ax.set(xlim=(0, 360), xticks=[0, 90, 180, 270, 360], ylim=(-top, top), yticks=np.arange(-top, top + 1, 5),
           xlabel=r'RU $\theta_j$ (' + fs.DEG + ')',
           ylabel=r'$\phi_j-\theta_j-\bar{\delta}_{\mathrm{syn}}$ (' + fs.DEG + ')')
    ax.set_yticklabels([fs.signed(v, 0) for v in np.arange(-top, top + 1, 5)])
    fs.legend_row(axo, handles, x=0.0, y=1.12, handlelength=2.2)


def _panel_c(fig, sd, a1):
    fs.letter(fig, 0.0, YC, 'C')
    ax = fs.axes(fig, 1.50, YAX, 3.55, H)
    fs.ref_h(ax, 1.0, lw=0.6)
    vals = {r: ss.per_fly(a1, r, 'occ_slope') for r, _ in RULES_C}
    flies = list(vals['fixed'].index)
    jit = dict(zip(flies, np.linspace(-0.1, 0.1, len(flies))))
    for f in flies:
        ax.plot([k + jit[f] for k in range(len(RULES_C))], [vals[r][f] for r, _ in RULES_C], color=C['band'],
                lw=0.5, zorder=1)
    lo = 1.0
    for k, (rule, _) in enumerate(RULES_C):
        v = vals[rule]
        st = fs.RULE_STYLE[_key(rule)]
        _pt(ax, [k + jit[f] for f in v.index], v.to_numpy(), rule, ms=st['ms'] - 0.4, z=3)
        ax.plot([k - 0.27, k + 0.27], [v.mean()] * 2, color=C['ink'], lw=1.5, zorder=4)
        lo = min(lo, float(v.min()))
        sd.add_many('C', f'{rule}: occupancy-weighted map slope', list(v.index), v.to_numpy(), source='a1_fly_level.csv')
        sd.add('C', f'{rule}: mean over flies', 'mean', float(v.mean()), source='a1_fly_level.csv')
    ax.set_xticks(range(len(RULES_C)))
    ax.set_xticklabels([('Heading-\nmatched' if rule == 'apsi_DA_k10_d1' else lab)
                        for rule, lab in RULES_C], rotation=55, ha='right', rotation_mode='anchor')
    for idx_tk, dx_pt in ((0, -4.5), (1, 0.5), (2, 2.0), (3, 2.5)):
        tk = ax.get_xticklabels()[idx_tk]
        tk.set_transform(tk.get_transform() + mtransforms.ScaledTranslation(dx_pt / 72, 0, fig.dpi_scale_trans))
    ax.set(xlim=(-0.5, len(RULES_C) - 0.5), ylim=(np.floor((lo - 0.01) * 50) / 50, 1.01),
           ylabel='Occupancy-weighted\n' + r'slope, $\bar{S}_{\mathrm{occ}}$')


def _panel_d(fig, sd, a1):
    fs.letter(fig, 5.35 - D_SHIFT_CM, YC, 'D')
    ax = fs.axes(fig, 6.60 - D_SHIFT_CM, YAX, 3.45, H)
    res = [ss.diff(a1, 'probe_rmse_late', f'apsi_DA_k10_d{d:g}', 'DA_k10') for d in DPSI]
    al = ss.diff(a1, 'probe_rmse_late', 'alloc_DA_k10', 'DA_k10')
    fx = ss.diff(a1, 'probe_rmse_late', 'fixed', 'DA_k10')
    sh = ss.diff(a1, 'probe_rmse_late', 'shuf_DA_k10', 'DA_k10')
    ls_al, ls_fx = fs.RULE_STYLE['alloc']['ls'], (0, (1.2, 1.2))
    fs.ref_h(ax, 0.0, color=C['DA_k10'], ls='-', lw=0.7)
    fs.ref_h(ax, al['mean'], color=fs.edge_color('alloc'), ls=ls_al, lw=1.0)
    fs.ref_h(ax, fx['mean'], color=C['fixed'], ls=ls_fx, lw=1.0)
    for d, r in zip(DPSI, res):
        ax.plot([d, d], [r['ci_low'], r['ci_high']], color=C['apsi'], lw=1.0, zorder=2, clip_on=False)
        sd.add('D', 'Heading-matched - DA_k10 (late RMSE)', d, r['mean'], ci_low=r['ci_low'], ci_high=r['ci_high'],
               n=r['n'], n_DAk10_better=r['n_pos'], p_t=r['p_t'], source='a1_fly_level.csv')
    fs.rule_plot(ax, DPSI, [r['mean'] for r in res], 'apsi_DA_k10_d1')
    ax.plot([1.0, 1.0], [sh['ci_low'], sh['ci_high']], color=C['shuf'], lw=1.0, zorder=2)
    _pt(ax, [1.0], [sh['mean']], 'shuf_DA_k10', z=5)
    for name, r in (('RU-matched - DA_k10', al), ('Constant - DA_k10', fx), ('Bin-shuffled - DA_k10 (1 deg x 60 s)', sh)):
        sd.add('D', name, 'reference', r['mean'], ci_low=r['ci_low'], ci_high=r['ci_high'], n=r['n'],
               n_DAk10_better=r['n_pos'], p_t=r['p_t'], source='a1_fly_level.csv')
    fs.log_ticks(ax, 'x', DPSI, DPSI_LABELS, lim=(0.36, 31))
    ax.set(ylim=(-0.35, 2.65), yticks=[0, 0.5, 1, 1.5, 2, 2.5], xlabel=r'Bin width $\Delta\psi$ (' + fs.DEG + ')',
           ylabel='Late RMSE \u2212 ' + fs.DA_K10 + ' (\u00b0)')
    handles = [fs.rule_handle('apsi_DA_k10_d1', fs.APSI),
               Line2D([], [], ls='none', marker=fs.RULE_STYLE['shuf']['marker'], ms=fs.RULE_STYLE['shuf']['ms'],
                      color=C['shuf'], label='Bin-shuffled')]
    fs.legend_row(ax, handles, y=1.03, ncol=1, handlelength=1.9)
    tr = mtransforms.blended_transform_factory(ax.transAxes, ax.transData)
    for lab, yv, col in (('RU-matched', al['mean'], fs.edge_color('alloc')), ('Constant', fx['mean'], C['fixed'])):
        ax.annotate(lab, (0.02, yv), xycoords=tr, xytext=(0, 1.5), textcoords='offset points', ha='left',
                    va='bottom', color=col, fontsize=fs.FS)


def _panel_e(fig, sd, a1):
    """Dot plot: one row per rule; filled marker, dwell component; open marker, bump-landmark component."""
    fs.letter(fig, 10.2, YC, 'E')
    ax = fs.axes(fig, 12.45, YAX, 2.3, H)   # moved right for the longer row labels
    n = len(RULES_E)
    hi_all = 0.0
    for k, (rule, lab) in enumerate(RULES_E):
        y = n - 1 - k
        col = C[_key(rule)]
        for mcol, filled, name in (('dwell_rms_deg', True, 'dwell'), ('reference_part_rms_deg', False, 'bump-landmark')):
            m, lo, hi = ss.mean_ci(ss.per_fly(a1, rule, mcol))
            ax.plot([lo, hi], [y, y], color=col, lw=1.0, zorder=2, clip_on=False)
            st = fs.RULE_STYLE[_key(rule)]
            ax.plot([m], [y], ls='none', marker=st['marker'], ms=st['ms'], color=col, mfc=col if filled else 'white',
                    mec=fs.edge_color(rule), mew=st['mew'], zorder=4, clip_on=False)
            hi_all = max(hi_all, hi)
            sd.add('E', f'{rule}: {name} component (deg)', 'mean', m, ci_low=lo, ci_high=hi, source='a1_fly_level.csv')
    ax.set_yticks(range(n)[::-1])
    ax.set_yticklabels([lab for _, lab in RULES_E])
    for t, (rule, _) in zip(ax.get_yticklabels(), RULES_E):
        t.set_color(fs.edge_color(rule))
    ax.tick_params(axis='y', length=0, pad=5)
    ax.spines['left'].set_visible(False)
    ax.set(xlim=(0, np.ceil(hi_all + 0.2)), ylim=(-0.6, n - 0.4), xlabel='RMS component (\u00b0)')
    fs.legend_row(ax, [fs.marker_handle('Dwell', 'o', C['muted'], True, ms=4.8),
                       fs.marker_handle('Bump\u2013landmark', 'o', C['muted'], False, ms=4.8)],
                  x=-0.05, y=1.03, ncol=1, handlelength=0.8)


def make(outdir=fs.FIG_DIR, formats=fs.FORMATS, tag='local', placeholder_b=False):
    a1 = ss.table('a1')
    sd = fs.SourceData()
    fig = fs.new_fig_cm(FIG_H)
    fs.letter(fig, 0.0, 0.0, 'A')
    add_pdf_panel(fig, 'Fig4A.pdf', A_X, A_Y, A_W)
    _panel_b(fig, sd, tag, placeholder_b)
    _panel_c(fig, sd, a1)
    _panel_d(fig, sd, a1)
    _panel_e(fig, sd, a1)
    fs.qa(fig, STEM)
    paths = save_with_pdf_panels(fig, STEM, outdir, formats)
    sd.write(Path(outdir) / 'source_data' / f'{STEM}_source_data.csv')
    return paths


if __name__ == '__main__':
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument('tag', nargs='?', default='local', help='dwell-geometry tag of example_<tag>.npz (panel B)')
    ap.add_argument('--supp-root', default=None, help='supplementary results root (default data/mechanistic_controls)')
    ap.add_argument('--outdir', default=str(fs.FIG_DIR))
    ap.add_argument('--formats', nargs='+', default=list(fs.FORMATS))
    ap.add_argument('--placeholder-b', action='store_true',
                    help='layout check only: draw an empty frame if example_<tag>.npz is missing')
    a = ap.parse_args()
    ss.set_root(a.supp_root)
    make(a.outdir, tuple(a.formats), a.tag, a.placeholder_b)
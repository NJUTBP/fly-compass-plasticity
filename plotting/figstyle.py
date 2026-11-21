"""Shared plotting design for the manuscript figures (Figures 1-6 and Supplementary Figures 1-10).

Figures are drawn at their final physical print width (15 cm wide, no rescaling) so that line weights
and font sizes remain exact across PDF, SVG, EPS, TIFF and PNG outputs.

Design rules
  * colours follow the MATLAB default order used in the group's earlier compass-model figures:
    one colour per learning rule, identical in every figure;
  * heat maps use a parula-like map; a landmark/heading trace drawn over a heat map is red with a thin white edge;
  * every rule also has its own marker, fill and line style, so curves and points stay distinguishable in
    grey-scale print;
  * colour-bar labels sit above the colour bar; legends are single rows above the axes;
  * no explanatory sentences, statistics columns or numbers inside the panels: these belong in the legend text;
  * text: 7.5 pt ticks and legends, 8 pt axis labels, 10 pt bold panel letters, nothing below 7 pt;
  * layout is given in centimetres from the top-left corner (axes(), letter()).

Only appearance is defined here; data are read by sources.py and never transformed by this module.
Set the environment variable FIG_PREVIEW=1 to stamp files as layout previews (used with stand-in data only).
"""
import io
import itertools
import os
import re
from pathlib import Path

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from matplotlib import font_manager, patheffects
from matplotlib.colors import LinearSegmentedColormap, to_hex, to_rgb
from matplotlib.lines import Line2D
from matplotlib.patches import Patch
from matplotlib.transforms import blended_transform_factory

ROOT = Path(__file__).resolve().parents[1]
FIG_DIR = ROOT / 'figures'
FORMATS = ('pdf', 'svg', 'png', 'tif', 'eps')
CM = 1 / 2.54
WIDTH_CM, MAX_H_CM = 15.0, 22.2
FULL_W, MAX_H = WIDTH_CM * CM, MAX_H_CM * CM
PREVIEW = os.environ.get('FIG_PREVIEW') == '1'
TICK_DIR = 'out'          # 'in' reproduces the MATLAB look of the earlier figures exactly


def _font():
    for name in ('Arial', 'Liberation Sans', 'Helvetica', 'DejaVu Sans'):
        try:
            font_manager.findfont(font_manager.FontProperties(family=name), fallback_to_default=False)
            return name
        except ValueError:
            continue
    return 'DejaVu Sans'


FONT = _font()          # Arial on Windows/macOS; metric-compatible Liberation Sans on Linux
FS, FS_LABEL, FS_LETTER, FS_MIN = 7.5, 8.0, 10.0, 7.0
LW, LW_REF, LW_AX = 1.3, 0.75, 0.6
MS = 5.0                # default marker size (pt)

# ---------------------------------------------------------------- colours
BLUE, ORANGE, YELLOW, PURPLE = '#0072BD', '#D95319', '#EDB120', '#7E2F8E'
GREEN, CYAN, DARKRED, RED = '#77AC30', '#4DBEEE', '#A2142F', '#E60000'
C = {'fixed': '#505050', 'DA_k10': BLUE, 'DA': CYAN, 'DA_k3': '#2A9AD8', 'DA_k30': '#00589A',
     'DA_k100': '#003C6E', 'vabs': ORANGE, 'alloc': YELLOW, 'shift': PURPLE, 'low': DARKRED, 'none': '#000000',
     'mean': '#8C8C8C', 'other': '#333333',
     'pi_orig': '#8C8C8C', 'pi_raw': '#A6C878', 'pi_cal': GREEN,
     'landmark': RED, 'pen': GREEN, 'epg': '#222222', 'heading': '#000000', 'R': '#4070C0',
     'ref': '#9A9A9A', 'muted': '#666666', 'ink': '#1A1A1A', 'light': '#D9D9D9', 'band': '#BFBFBF'}

DA_K10 = r'DA$_{\mathrm{k10}}$'
DA_K100 = r'DA$_{\mathrm{k100}}$'
VABS = r'$|v|$'          # angular speed |v| (the variable)
SPEED = 'Speed'          # label of the speed-proportional gate (revision 2026-10-29)
RULE_LABEL = {'fixed': 'Constant', 'DA_k10': DA_K10, 'DA': 'DA', 'vabs': SPEED, 'alloc_DA_k10': 'RU-matched',
              'alloc': 'RU-matched', 'none': 'No plasticity', 'const_low': 'Constant/3', 'speed': 'Bounded speed',
              'DA_k3': r'DA$_{\mathrm{k3}}$', 'DA_k30': r'DA$_{\mathrm{k30}}$', 'DA_k100': DA_K100,
              'shift': 'Shifted'}
DEG, PER_S, DEG_S = '\u00b0', r's$^{-1}$', '\u00b0 s$^{-1}$'
MINUS = '\u2212'


def _parula_like():
    """Blue-to-yellow map sampled at 11 points from the MATLAB default (parula) map used in the earlier figures."""
    anchors = [(0.208, 0.166, 0.529), (0.125, 0.324, 0.830), (0.063, 0.474, 0.855), (0.049, 0.577, 0.823),
               (0.027, 0.664, 0.761), (0.218, 0.725, 0.619), (0.487, 0.749, 0.484), (0.718, 0.741, 0.390),
               (0.914, 0.726, 0.306), (0.979, 0.827, 0.163), (0.976, 0.983, 0.054)]
    return LinearSegmentedColormap.from_list('parula_like', anchors, N=256)


PARULA = _parula_like()

# Marker, fill and line style per rule: redundant with colour for grey-scale print and colour-vision deficits.
RULE_STYLE = {
    'fixed':  dict(marker='o', ls='-', lw=1.3, ms=5.0, mfc='white', mew=1.1),
    'DA_k10': dict(marker='s', ls='-', lw=1.5, ms=4.8, mfc=None, mew=0.9),
    'vabs':   dict(marker='^', ls=(0, (4, 1.6)), lw=1.35, ms=5.6, mfc=None, mew=0.9),
    'alloc':  dict(marker='D', ls=(0, (5, 1.5, 1, 1.5)), lw=1.35, ms=4.6, mfc=None, mew=0.9),
    'shift':  dict(marker='v', ls=(0, (1.5, 1.2)), lw=1.2, ms=5.6, mfc='white', mew=1.1),
    'DA':     dict(marker='o', ls=(0, (3, 1.5)), lw=1.3, ms=4.8, mfc=None, mew=0.9),
    'none':   dict(marker='x', ls=(0, (1, 1.2)), lw=1.0, ms=5.0, mew=1.1),
}
RULE_STYLE['alloc_DA_k10'] = RULE_STYLE['alloc']
_KEY = {'alloc_DA_k10': 'alloc'}


def darker(color, f=0.75):
    return to_hex([f * c for c in to_rgb(color)])


def edge_color(rule):
    """Marker edge: the rule colour, darkened for the light yellow so that markers keep a visible outline."""
    col = C.get(_KEY.get(rule, rule), C['other'])
    return darker(col, 0.80) if col == YELLOW else col


def rule_plot(ax, xs, ys, rule, **kw):
    """Draw one rule with its colour/marker/line style.  The data arrays are passed through unchanged."""
    key = _KEY.get(rule, rule)
    st = RULE_STYLE.get(key, RULE_STYLE['DA'])
    col = C.get(key, C['other'])
    kw.setdefault('zorder', 3)
    kw.setdefault('clip_on', False)
    return ax.plot(xs, ys, color=col, marker=st['marker'], ls=st['ls'], lw=st['lw'], ms=st['ms'],
                   mfc=st['mfc'] if st.get('mfc') else col, mec=edge_color(key), mew=st['mew'], **kw)


def rule_handle(rule, label=None, line=True):
    key = _KEY.get(rule, rule)
    st = RULE_STYLE.get(key, RULE_STYLE['DA'])
    col = C.get(key, C['other'])
    return Line2D([], [], color=col, marker=st['marker'], ls=st['ls'] if line else 'none', lw=st['lw'], ms=st['ms'],
                  mfc=st['mfc'] if st.get('mfc') else col, mec=edge_color(key), mew=st['mew'],
                  label=label or RULE_LABEL.get(rule, rule))


def rule_bar(rule, tint=False):
    """Bar fill/edge for a rule: Constant is an open bar (as its open marker); tint=True for bars carrying points."""
    key = _KEY.get(rule, rule)
    col = C.get(key, C['other'])
    if key == 'fixed':
        return dict(facecolor='white', edgecolor=col, linewidth=0.9)
    return dict(facecolor=blend(col, 0.35) if tint else col, edgecolor=edge_color(key), linewidth=0.9)


def apply_style():
    fams = list(dict.fromkeys([FONT, 'Arial', 'Liberation Sans', 'Helvetica', 'DejaVu Sans']))
    plt.rcParams.update({
        'font.family': 'sans-serif', 'font.sans-serif': fams, 'font.size': FS,
        'axes.labelsize': FS_LABEL, 'axes.titlesize': FS, 'xtick.labelsize': FS, 'ytick.labelsize': FS,
        'legend.fontsize': FS, 'legend.frameon': False, 'legend.handlelength': 1.5, 'legend.borderaxespad': 0.0,
        'legend.handletextpad': 0.35, 'legend.columnspacing': 1.0, 'legend.labelspacing': 0.25,
        'legend.borderpad': 0.1,
        'axes.linewidth': LW_AX, 'axes.edgecolor': '#1A1A1A', 'axes.labelcolor': C['ink'], 'text.color': C['ink'],
        'axes.spines.top': False, 'axes.spines.right': False, 'axes.grid': False,
        'axes.labelpad': 2.5, 'axes.titlepad': 3.0, 'axes.titleweight': 'normal',
        'xtick.color': '#1A1A1A', 'ytick.color': '#1A1A1A', 'xtick.direction': TICK_DIR,
        'ytick.direction': TICK_DIR, 'xtick.major.width': LW_AX, 'ytick.major.width': LW_AX,
        'xtick.minor.width': 0.45, 'ytick.minor.width': 0.45, 'xtick.major.size': 2.6, 'ytick.major.size': 2.6,
        'xtick.minor.size': 1.5, 'ytick.minor.size': 1.5, 'xtick.major.pad': 1.8, 'ytick.major.pad': 1.8,
        'lines.linewidth': LW, 'lines.markersize': MS, 'lines.solid_capstyle': 'butt',
        'errorbar.capsize': 2.0, 'image.interpolation': 'nearest',
        'pdf.fonttype': 42, 'ps.fonttype': 42, 'svg.fonttype': 'none', 'svg.hashsalt': 'hd-manuscript',
        'mathtext.fontset': 'custom', 'mathtext.rm': FONT, 'mathtext.it': f'{FONT}:italic',
        'mathtext.bf': f'{FONT}:bold', 'mathtext.sf': FONT, 'mathtext.cal': FONT, 'mathtext.fallback': 'stixsans',
        'figure.facecolor': 'white', 'savefig.facecolor': 'white', 'axes.unicode_minus': True,
        'axes.xmargin': 0.0, 'axes.ymargin': 0.0,
    })


# ------------------------------------------------------------------ geometry in centimetres
def new_fig_cm(height_cm, width_cm=WIDTH_CM):
    if height_cm > MAX_H_CM + 1e-9:
        raise ValueError(f'figure height {height_cm} cm exceeds {MAX_H_CM} cm')
    apply_style()
    return plt.figure(figsize=(width_cm * CM, height_cm * CM))


def _wh(fig):
    w, h = fig.get_size_inches()
    return w / CM, h / CM


def axes(fig, x, y, w, h, frame=False, **kw):
    """Axes x cm from the left edge and y cm from the top edge, w x h cm.  Open axes unless frame=True."""
    W, H = _wh(fig)
    ax = fig.add_axes([x / W, 1 - (y + h) / H, w / W, h / H], **kw)
    for side in ('top', 'right'):
        ax.spines[side].set_visible(bool(frame))
    for sp in ax.spines.values():
        sp.set_linewidth(LW_AX)
    return ax


def letter(fig, x, y, s):
    """Bold panel letter with its top-left corner at (x, y) cm."""
    W, H = _wh(fig)
    return fig.text(x / W, 1 - y / H, s, fontsize=FS_LETTER, fontweight='bold', ha='left', va='top')


def text_cm(fig, x, y, s, **kw):
    W, H = _wh(fig)
    kw.setdefault('fontsize', FS)
    return fig.text(x / W, 1 - y / H, s, **kw)


def hide_x(ax):
    ax.tick_params(axis='x', which='both', bottom=False, labelbottom=False)
    ax.spines['bottom'].set_visible(False)


def hide_y(ax):
    ax.tick_params(axis='y', which='both', left=False, labelleft=False)
    ax.spines['left'].set_visible(False)


def ref_h(ax, y, color=None, ls=(0, (3, 2)), lw=LW_REF, zorder=1, **kw):
    return ax.axhline(y, color=color or C['ref'], ls=ls, lw=lw, zorder=zorder, **kw)


def ref_v(ax, x, color=None, ls=(0, (3, 2)), lw=LW_REF, zorder=1, **kw):
    return ax.axvline(x, color=color or C['ref'], ls=ls, lw=lw, zorder=zorder, **kw)


def end_label(ax, y, s, color=None, x=1.0, dx=2, va='center', ha='left', **kw):
    """Direct label just right of the axes at data height y (no legend needed)."""
    tr = blended_transform_factory(ax.transAxes, ax.transData)
    return ax.annotate(s, xy=(x, y), xycoords=tr, xytext=(dx, 0), textcoords='offset points', ha=ha, va=va,
                       color=color or C['ink'], fontsize=FS, annotation_clip=False, **kw)


def legend_row(ax, handles, x=0.0, y=1.03, loc='lower left', **kw):
    """All entries in one row, just above the axes (or anywhere via x, y, loc in axes fractions)."""
    kw.setdefault('ncol', len(handles))
    kw.setdefault('handlelength', 1.5)
    kw.setdefault('columnspacing', 0.9)
    kw.setdefault('handletextpad', 0.35)
    leg = ax.legend(handles=handles, loc=loc, bbox_to_anchor=(x, y), borderaxespad=0.0, frameon=False, **kw)
    leg.set_zorder(10)
    return leg


def marker_handle(label, marker='o', color=None, filled=True, ms=None, **kw):
    col = color or C['ink']
    return Line2D([], [], ls='none', marker=marker, ms=ms or MS, color=col, mec=col, mfc=col if filled else 'white',
                  mew=1.0, label=label, **kw)


def line_handle(label, color=None, ls='-', lw=None, **kw):
    return Line2D([], [], color=color or C['ink'], ls=ls, lw=lw or LW, label=label, **kw)


def patch_handle(label, **kw):
    return Patch(label=label, **kw)


def colorbar_top(fig, mappable, x, y, w, h, label, ticks=None, ticklabels=None):
    """Vertical colour bar at (x, y, w, h) cm with its label centred above it (as in the earlier figures)."""
    cax = axes(fig, x, y, w, h, frame=True)
    cb = fig.colorbar(mappable, cax=cax, ticks=ticks)
    cb.outline.set_linewidth(LW_AX)
    cb.ax.tick_params(length=2.0, width=LW_AX, labelsize=FS, direction='out', pad=1.5)
    if ticklabels is not None:
        cb.ax.set_yticklabels(ticklabels)
    cax.set_title(label, fontsize=FS_LABEL, pad=3.0)
    return cb


def halo(lw):
    """White edge under a line drawn on a heat map; keeps the line readable in grey-scale print."""
    return [patheffects.withStroke(linewidth=lw, foreground='white')]


def zoom_lines(fig, src_ax, x0, x1, y, dst_ax, color=None, lw=0.6):
    """Two thin lines from the data points (x0, y), (x1, y) of src_ax to the top corners of dst_ax."""
    fig.canvas.draw()
    inv = fig.transFigure.inverted()
    for xs, xd in ((x0, 0.0), (x1, 1.0)):
        p = inv.transform(src_ax.transData.transform((xs, y)))
        q = inv.transform(dst_ax.transAxes.transform((xd, 1.0)))
        fig.add_artist(Line2D([p[0], q[0]], [p[1], q[1]], transform=fig.transFigure, color=color or C['ref'],
                              lw=lw, zorder=0))


def log_ticks(ax, axis, ticks, labels=None, lim=None):
    from matplotlib.ticker import FixedLocator, NullFormatter, NullLocator
    a = ax.xaxis if axis == 'x' else ax.yaxis
    (ax.set_xscale if axis == 'x' else ax.set_yscale)('log')
    a.set_major_locator(FixedLocator(ticks))
    a.set_minor_locator(NullLocator())
    a.set_minor_formatter(NullFormatter())
    (ax.set_xticklabels if axis == 'x' else ax.set_yticklabels)(labels or [f'{t:g}' for t in ticks])
    if lim:
        (ax.set_xlim if axis == 'x' else ax.set_ylim)(*lim)


def break_marks(ax, side, size=0.10, h=None):
    """Two short diagonal strokes at the bottom spine marking an axis break (side='left'|'right')."""
    W = ax.get_position().width * _wh(ax.figure)[0]
    Hh = ax.get_position().height * _wh(ax.figure)[1]
    x = 1.0 if side == 'right' else 0.0
    dx, dy = size / W, size / Hh
    ax.plot([x - dx / 2, x + dx / 2], [-dy, dy], transform=ax.transAxes, color='#1A1A1A', lw=LW_AX,
            clip_on=False, zorder=5)


def window_bar(ax, x0, x1, label='late-probe window', y=1.03, color=None):
    """Thin bar above the axes marking an averaging window (replaces background shading)."""
    tr = blended_transform_factory(ax.transData, ax.transAxes)
    col = color or C['band']
    ax.plot([x0, x1], [y, y], transform=tr, color=col, lw=2.2, solid_capstyle='butt', clip_on=False, zorder=4)
    if label:
        ax.text(np.sqrt(x0 * x1) if ax.get_xscale() == 'log' else 0.5 * (x0 + x1), y + 0.035, label, transform=tr,
                ha='center', va='bottom', color=C['muted'], fontsize=FS)


def nice_ticks(lo, hi, n=4):
    """Round tick positions covering [lo, hi] with about n intervals."""
    span = max(hi - lo, 1e-12)
    raw = span / n
    mag = 10 ** np.floor(np.log10(raw))
    step = min((s * mag for s in (1, 2, 2.5, 5, 10) if s * mag >= raw), default=10 * mag)
    return np.arange(np.floor(lo / step) * step, hi + 0.5 * step, step), step


def signed(v, nd=2):
    return f'{v:.{nd}f}'.replace('-', MINUS)


def fmt_p(p):
    """p value with two significant digits, rounded half up (the convention of the manuscript text)."""
    from decimal import Decimal, ROUND_HALF_UP
    d = Decimal(repr(float(p)))
    return format(d.quantize(Decimal(1).scaleb(d.adjusted() - 1), rounding=ROUND_HALF_UP), 'f')


def blend(color, alpha, background='#FFFFFF'):
    """Opaque colour equivalent to `color` at `alpha` over `background` (EPS has no transparency)."""
    c, b = to_rgb(color), to_rgb(background)
    return to_hex([alpha * x + (1 - alpha) * y for x, y in zip(c, b)])


# ------------------------------------------------------------------ forest plots (paired contrasts)
def forest(ax, rows, xlabel, xlim, *, header=None, zero=0.0, ms=None, lw=1.2, row_h=1.0, right_x=1.03):
    """rows: dicts with label, mean, lo, hi, color, marker='o', filled=True, dy=0 (vertical offset within the row),
    right='' (optional text column), right_color=None, label_color=None, italic=False; or {'group': 'text'}.
    Rows are drawn top to bottom; rows with the same 'label' and same_row=True share one row.
    Returns the y position of every row (for source-data bookkeeping)."""
    ms = ms or MS
    ys, y, labels_seen = [], 0.0, []
    for r in rows:
        if r.get('same_row') and ys:
            ys.append(ys[-1])
            continue
        ys.append(y)
        y -= row_h
    ys = [v - min(ys) for v in ys]
    tr = blended_transform_factory(ax.transAxes, ax.transData)
    ticks, labels, styles = [], [], []
    for yy, r in zip(ys, rows):
        if 'group' in r:
            ax.text(-0.02, yy, r['group'], transform=tr, ha='right', va='center', color=C['muted'],
                    style='italic', fontsize=FS)
            continue
        col = r.get('color', C['ink'])
        yp = yy + r.get('dy', 0.0)
        ax.plot([r['lo'], r['hi']], [yp, yp], color=col, lw=lw, solid_capstyle='butt', zorder=2, clip_on=False)
        mec = darker(col, 0.8) if col == YELLOW else col
        ax.plot([r['mean']], [yp], marker=r.get('marker', 'o'), ms=r.get('ms', ms),
                mfc=col if r.get('filled', True) else 'white', mec=mec, mew=1.0, ls='none', zorder=3,
                clip_on=False)
        if not r.get('same_row'):
            ticks.append(yy)
            labels.append(r['label'])
            styles.append((r.get('label_color') or C['ink'], r.get('italic', False)))
        if r.get('right'):
            ax.text(right_x, yp, r['right'], transform=tr, ha='left', va='center', fontsize=FS,
                    color=r.get('right_color') or C['ink'], clip_on=False)
    if header:
        ax.text(right_x, max(ys) + 0.85 * row_h, header, transform=tr, ha='left', va='center', fontsize=FS,
                color=C['muted'], style='italic', clip_on=False)
    ax.set_yticks(ticks)
    ax.set_yticklabels(labels)
    for t, (col, it) in zip(ax.get_yticklabels(), styles):
        t.set_color(col)
        if it:
            t.set_style('italic')
    ax.tick_params(axis='y', length=0, pad=3)
    ax.spines['left'].set_visible(False)
    if zero is not None:
        ref_v(ax, zero)
    ax.set_xlim(*xlim)
    ax.set_ylim(min(ys) - 0.6 * row_h, max(ys) + 0.6 * row_h)
    ax.set_xlabel(xlabel)
    return ys


def column(ax, rows, ys, key, x, header=None, color=None, ha='left'):
    """Extra right-hand text column (axes-fraction x) aligned with forest rows; rows[i][key] is printed."""
    tr = blended_transform_factory(ax.transAxes, ax.transData)
    for y, r in zip(ys, rows):
        if r.get(key):
            ax.text(x, y, r[key], transform=tr, ha=ha, va='center', fontsize=FS,
                    color=r.get(key + '_color') or color or C['ink'], clip_on=False)
    if header:
        ax.text(x, max(ys) + 0.85, header, transform=tr, ha=ha, va='center', fontsize=FS, color=C['muted'],
                style='italic', clip_on=False)


# ------------------------------------------------------------------ source data
class SourceData:
    """Every plotted number -> figures/source_data/<stem>_source_data.csv."""

    def __init__(self):
        self.rows = []

    def add(self, panel_id, series, x, y, **extra):
        self.rows.append({'panel': panel_id, 'series': series, 'x': x, 'y': y, **extra})

    def add_many(self, panel_id, series, xs, ys, **extra):
        for x, y in zip(xs, ys):
            self.add(panel_id, series, x, y, **extra)

    def write(self, path):
        path = Path(path)
        path.parent.mkdir(parents=True, exist_ok=True)
        pd.DataFrame(self.rows).to_csv(path, index=False)
        return path


# ------------------------------------------------------------------ automatic checks and export
def _drawn_texts(fig):
    out = list(fig.texts)
    for ax in fig.axes:
        if not ax.get_visible():
            continue
        out += list(ax.texts) + [getattr(ax, n) for n in ('title', '_left_title', '_right_title') if hasattr(ax, n)]
        if ax.axison:
            out += [ax.xaxis.label, ax.yaxis.label]
            for axis in (ax.xaxis, ax.yaxis):
                if not axis.get_visible():
                    continue
                for tk in axis._update_ticks():
                    out += [lab for lab in (tk.label1, tk.label2) if lab.get_visible()]
        if ax.get_legend():
            out += list(ax.get_legend().get_texts())
    for leg in fig.legends:
        out += list(leg.get_texts())
    return [t for t in out if t.get_visible() and t.get_text().strip()]


def qa(fig, stem, min_font=FS_MIN):
    """Content inside the canvas, no text below min_font, no overlapping text boxes."""
    fig.canvas.draw()
    r = fig.canvas.get_renderer()
    W, H = fig.get_size_inches()
    issues = []
    bb = fig.get_tightbbox(r)
    if bb.x0 < -0.01 or bb.y0 < -0.01 or bb.x1 > W + 0.01 or bb.y1 > H + 0.01:
        issues.append(f'content outside the {W:.2f} x {H:.2f} in canvas: {tuple(round(v, 2) for v in bb.extents)}')
    texts = _drawn_texts(fig)
    issues += [f'font {t.get_fontsize():.1f} pt: {t.get_text()[:30]!r}' for t in texts
               if t.get_fontsize() < min_font - 1e-6]
    boxes = [(t, t.get_window_extent(r)) for t in texts]
    for (t1, b1), (t2, b2) in itertools.combinations(boxes, 2):
        if min(b1.x1, b2.x1) - max(b1.x0, b2.x0) > 1.0 and min(b1.y1, b2.y1) - max(b1.y0, b2.y0) > 1.0:
            issues.append(f'text overlap: {t1.get_text()[:28]!r} / {t2.get_text()[:28]!r}')
    print(f'  QA {stem}: {W / CM:.1f} x {H / CM:.1f} cm, {len(texts)} text items, '
          + ('no issues' if not issues else f'{len(issues)} issue(s)'))
    for i in issues:
        print(f'    - {i}')
    return issues


PREVIEW_NOTE = 'Layout preview drawn with synthetic stand-in data \u2013 not results'


def _stamp_png(path):
    """Add a strip below the image with the preview note (the figure itself is left untouched)."""
    from PIL import Image, ImageDraw, ImageFont
    im = Image.open(path).convert('RGB')
    pad = max(40, im.height // 60)
    out = Image.new('RGB', (im.width, im.height + pad), 'white')
    out.paste(im, (0, 0))
    try:
        font = ImageFont.truetype(font_manager.findfont(FONT), int(pad * 0.55))
    except Exception:
        font = ImageFont.load_default()
    ImageDraw.Draw(out).text((im.width - 10, im.height + pad // 2), PREVIEW_NOTE, fill=(192, 0, 0), font=font,
                             anchor='rm')
    out.save(path)


def save(fig, stem, outdir=FIG_DIR, formats=FORMATS):
    from PIL import Image
    outdir = Path(outdir)
    outdir.mkdir(parents=True, exist_ok=True)
    W, H = fig.get_size_inches()
    if W > FULL_W + 1e-6 or H > MAX_H + 1e-6:
        raise ValueError(f'{stem}: {W / CM:.2f} x {H / CM:.2f} cm exceeds the artwork limits')
    if PREVIEW and any(ext != 'png' for ext in formats):
        fig.text(0.997, 0.997, PREVIEW_NOTE, ha='right', va='top', fontsize=6, color='#C00000')
    paths = []
    for ext in formats:
        p = outdir / f'{stem}.{ext}'
        if ext == 'png':
            fig.savefig(p, dpi=300)
            if PREVIEW:
                _stamp_png(p)
        elif ext in ('tif', 'tiff'):
            buf = io.BytesIO()
            fig.savefig(buf, format='png', dpi=600)
            Image.open(buf).convert('RGB').save(p, compression='tiff_lzw', dpi=(600, 600))
        elif ext == 'eps':
            fig.savefig(p, format='eps')
        elif ext == 'pdf':
            fig.savefig(p, metadata={'CreationDate': None})
        elif ext == 'svg':
            fig.savefig(p, metadata={'Date': None})
            txt = p.read_text(encoding='utf-8')
            txt = re.sub(r"font-family: '([^',]+)'(?=[;\"])",
                         lambda m: "font-family: " + ", ".join(f"'{f}'" for f in dict.fromkeys(
                             [m.group(1), 'Arial', 'Liberation Sans', 'Helvetica'])) + ", sans-serif", txt)
            p.write_text(txt, encoding='utf-8')
        else:
            fig.savefig(p)
        paths.append(p)
    plt.close(fig)
    return paths


# ---------------------------------------------------------------- supplementary-experiment rules (revision 2026-10-24)
# Colours and markers as added on 2026-10-24; display labels follow the manuscript nomenclature (revision 2026-10-29).
C.update({'apsi': '#3E9B3A', 'shuf': '#00589A', 'apsiuni': DARKRED})
RULE_STYLE.update({
    'apsi':    dict(marker='h', ls=(0, (6, 1.6)), lw=1.3, ms=5.4, mfc=None, mew=0.9),
    'shuf':    dict(marker='d', ls=(0, (1.2, 1.2)), lw=1.3, ms=5.6, mfc=None, mew=0.9),
    'apsiuni': dict(marker='P', ls=(0, (4, 1.2, 1.2, 1.2)), lw=1.3, ms=5.8, mfc=None, mew=0.9),
})
for _r in ('apsi_DA_k10_d0.5', 'apsi_DA_k10_d1', 'apsi_DA_k10_d2', 'apsi_DA_k10_d5.625', 'apsi_DA_k10_d11.25',
           'apsi_DA_k10_d22.5', 'apsi_vabs_d1'):
    _KEY[_r] = 'apsi'
_KEY.update({'shuf_DA_k10': 'shuf', 'shuf_vabs': 'shuf', 'apsiuni_d1': 'apsiuni'})
APSI = 'Heading-matched'
RULE_LABEL.update({'apsi': APSI, 'apsi_DA_k10_d1': APSI, 'shuf': 'Bin-shuffled', 'shuf_DA_k10': 'Bin-shuffled',
                   'apsiuni': 'Heading-uniform', 'apsiuni_d1': 'Heading-uniform'})

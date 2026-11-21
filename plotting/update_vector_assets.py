#!/usr/bin/env python3
"""Programmatically update vector labels on plotting/assets/Fig1A.pdf and Fig4A.pdf
while preserving 100% of the original vector artwork, gradients, and fonts.

Updates applied:
  1. Fig1A.pdf (782 x 468 pt):
     - Replace 'W / plastic' with italic subscript '$W_{ij}$' / '(plastic)'
     - Clarify ring shift labels as '+Δθ shift (CCW)' (Right P-EN, orange) and '−Δθ shift (CW)' (Left P-EN, green)
     - Clarify top-right fly turn label as 'v(t) > 0'
     - Add counterclockwise directional arc arrows labelled '+θ_i' (inside E-PG ring) and '+θ_j' (inside RU ring)
  2. Fig4A.pdf (946 x 297 pt):
     - Right schematic x-axis: 'Landmark position, μ'
     - Right schematic y-axis: 'Decoded heading, ψ̂'
"""
import io
import shutil
from pathlib import Path

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib import font_manager
from matplotlib.patches import FancyArrowPatch, Rectangle
from pypdf import PdfReader, PdfWriter

ASSETS = Path(__file__).resolve().parent / 'assets'
BACKUP = ASSETS / '_backup_pre_revision'


def _font():
    for name in ('Arial', 'Liberation Sans', 'Helvetica', 'DejaVu Sans'):
        try:
            font_manager.findfont(font_manager.FontProperties(family=name), fallback_to_default=False)
            return name
        except ValueError:
            continue
    return 'DejaVu Sans'


FONT = _font()
plt.rcParams.update({
    'font.family': 'sans-serif',
    'font.sans-serif': [FONT, 'Liberation Sans', 'DejaVu Sans'],
    'pdf.fonttype': 42,
    'mathtext.fontset': 'custom',
    'mathtext.rm': FONT,
    'mathtext.it': f'{FONT}:italic',
    'mathtext.bf': f'{FONT}:bold',
    'mathtext.sf': FONT,
    'mathtext.cal': FONT,
    'mathtext.fallback': 'stixsans',
})


def _overlay_pdf(src_pdf: Path, dst_pdf: Path, draw_fn):
    rd = PdfReader(str(src_pdf))
    pg = rd.pages[0]
    W = float(pg.mediabox.width)
    H = float(pg.mediabox.height)

    fig = plt.figure(figsize=(W / 72.0, H / 72.0))
    ax = fig.add_axes([0, 0, 1, 1])
    ax.set_xlim(0, W)
    ax.set_ylim(0, H)
    ax.set_axis_off()
    ax.patch.set_alpha(0.0)
    fig.patch.set_alpha(0.0)

    draw_fn(ax, W, H)

    buf = io.BytesIO()
    fig.savefig(buf, format='pdf', transparent=True, metadata={'CreationDate': None})
    plt.close(fig)

    wr = PdfWriter()
    base = wr.add_page(pg)
    ov = PdfReader(io.BytesIO(buf.getvalue())).pages[0]
    base.merge_page(ov)
    with open(dst_pdf, 'wb') as f:
        wr.write(f)


def update_fig1a(src: Path, dst: Path):
    def draw(ax, W, H):
        blue_col = (0.031, 0.271, 0.580)
        ink_col = '#1A1A1A'
        muted_col = '#555555'

        # 1. Tight mask over 'W' (x=478.6, y=207.8) and 'plastic' (x=459.6, y=183.8) without touching blue fan lines
        ax.add_patch(Rectangle((458.5, 180.0), 62.0, 48.0, fc='white', ec='none', zorder=2))
        ax.text(489.5, 211.0, r'$W_{ij}$', color=blue_col, fontsize=20.5,
                ha='center', va='baseline', zorder=3)
        ax.text(489.5, 184.5, '(plastic)', color=blue_col, fontsize=17.0,
                ha='center', va='baseline', zorder=3)

        # 2. Mask & replace 'CCW shift' and 'CW shift'
        ax.add_patch(Rectangle((65, 265), 110, 24, fc='white', ec='none', zorder=2))
        ax.add_patch(Rectangle((320, 265), 95, 24, fc='white', ec='none', zorder=2))
        ax.text(171, 270.5, r'$+\Delta\theta$ shift (CCW)', color='#D95F02', fontsize=14.6, fontweight='bold',
                ha='right', va='baseline', zorder=3)
        ax.text(323, 270.5, r'$-\Delta\theta$ shift (CW)', color='#1B7837', fontsize=14.6, fontweight='bold',
                ha='left', va='baseline', zorder=3)

        # 3. Mask & replace top-right fly 'v(t)' with 'v(t) > 0'
        ax.add_patch(Rectangle((602, 420), 55, 28, fc='white', ec='none', zorder=2))
        ax.text(630, 426.6, r'$v(t) > 0$', color=ink_col, fontsize=19.0,
                ha='center', va='baseline', zorder=3)

        # 4. Counterclockwise angle-increase arcs inside E-PG and RU rings (clear of internal curves)
        arc_epg = FancyArrowPatch((224, 105), (274, 105), connectionstyle='arc3,rad=0.34',
                                  arrowstyle='-|>,head_length=5.2,head_width=3.3',
                                  lw=1.4, color=muted_col, zorder=3)
        ax.add_patch(arc_epg)
        ax.text(249, 107, r'$+\theta_i$', color=muted_col, fontsize=15.0, ha='center', va='bottom', zorder=3)

        arc_ru = FancyArrowPatch((576, 128), (620, 108), connectionstyle='arc3,rad=0.32',
                                 arrowstyle='-|>,head_length=5.2,head_width=3.3',
                                 lw=1.4, color=blue_col, zorder=3)
        ax.add_patch(arc_ru)
        ax.text(603, 123, r'$+\theta_j$', color=blue_col, fontsize=15.0, ha='center', va='bottom', zorder=3)

    _overlay_pdf(src, dst, draw)


def update_fig4a(src: Path, dst: Path):
    def draw(ax, W, H):
        col = '#383838'
        # 1. Right panel x-axis: 'Landmark position, μ'
        ax.add_patch(Rectangle((725, 6), 205, 26, fc='white', ec='none', zorder=2))
        ax.text(826, 14.5, r'Landmark position, $\mu$', color=col, fontsize=17.2,
                ha='center', va='baseline', zorder=3)

        # 2. Right panel y-axis: 'Decoded heading, ψ̂'
        ax.add_patch(Rectangle((670, 65), 28, 178, fc='white', ec='none', zorder=2))
        ax.text(685.5, 155, r'Decoded heading, $\hat{\psi}$', color=col, fontsize=17.2,
                rotation=90, ha='center', va='center', zorder=3)

    _overlay_pdf(src, dst, draw)


def main():
    BACKUP.mkdir(parents=True, exist_ok=True)
    for name in ('Fig1A.pdf', 'Fig4A.pdf'):
        if not (BACKUP / name).exists():
            shutil.copy2(ASSETS / name, BACKUP / name)
    update_fig1a(BACKUP / 'Fig1A.pdf', ASSETS / 'Fig1A.pdf')
    update_fig4a(BACKUP / 'Fig4A.pdf', ASSETS / 'Fig4A.pdf')
    print('Updated Fig1A.pdf and Fig4A.pdf successfully.')


if __name__ == '__main__':
    main()

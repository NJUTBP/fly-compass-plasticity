"""Supplement-only presentation refinements; the main-figure style stays unchanged.

Reuse the main figures' colours, typography and export settings. Larger markers
and uncluttered contrast plots apply only to scripts that import this module.
"""
import figstyle as _main
from figstyle import *  # noqa: F401,F403 - retain the existing plotting interface

MS = 5.6
RULE_STYLE = {key: dict(style, ms=style['ms'] * 1.12)
              for key, style in _main.RULE_STYLE.items()}


def rule_plot(ax, xs, ys, rule, **kw):
    lines = _main.rule_plot(ax, xs, ys, rule, **kw)
    for item in lines:
        item.set_markersize(item.get_markersize() * 1.12)
    return lines


def rule_handle(rule, label=None, line=True):
    handle = _main.rule_handle(rule, label, line)
    handle.set_markersize(handle.get_markersize() * 1.12)
    return handle


def marker_handle(label, marker='o', color=None, filled=True, ms=None, **kw):
    return _main.marker_handle(label, marker, color, filled, ms or MS, **kw)


def forest(ax, rows, xlabel, xlim, **kw):
    # Statistical results remain in the input rows and exported source tables.
    # Only the presentation copy omits classification headings and text columns.
    clean = [{k: v for k, v in row.items() if k not in ('right', 'right_color')}
             for row in rows if 'group' not in row]
    kw['header'] = None
    kw.setdefault('ms', MS)
    return _main.forest(ax, clean, xlabel, xlim, **kw)


def qa(fig, stem, min_font=FS_MIN):
    issues = _main.qa(fig, stem, min_font)
    if issues:
        raise ValueError(f'{stem}: layout validation failed; see the reported issues')
    return issues

#!/usr/bin/env python3
"""Official entry point: regenerate the manuscript figures from precomputed data in data/ (no simulation is run).

  python plotting/run_all_figures.py                       # Figures 1-6 and S1-S10
  python plotting/run_all_figures.py --only 4 5 S4 S5 S6   # selected figures
  python plotting/run_all_figures.py --check               # verify inputs and scripts, draw nothing
  python plotting/run_all_figures.py --formats pdf png
Outputs: figures/Fig1-Fig6.*, figures/si/S1_Fig-S10_Fig.*, figures/source_data/*.csv
"""
import argparse
import importlib
import sys
import time
from pathlib import Path

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent
sys.path.insert(0, str(HERE))
MAIN = {str(n): f'plot_figure{n:02d}' for n in range(1, 7)}
SI = {f'S{n}': f'plot_supplementary{n:02d}' for n in range(1, 11)}


def check_inputs(targets, dwell_tag):
    problems = []
    if '4' in targets and not (ROOT / 'data' / 'dwell_geometry' / f'example_{dwell_tag}.npz').exists():
        problems.append(f'missing data/dwell_geometry/example_{dwell_tag}.npz (Figure 4B)')
    import supp_sources as ss
    for t in targets:
        problems += [f'missing {p} (required for {t})' for p in ss.missing(t)]
    return problems


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument('--only', nargs='+', help='figure ids, e.g. 1 3 S2 (default: all)')
    ap.add_argument('--formats', nargs='+', default=['pdf', 'svg', 'png', 'tif', 'eps'])
    ap.add_argument('--outdir', default=str(ROOT / 'figures'))
    ap.add_argument('--dwell-tag', default='local', help='Figure 4 analysis tag (default: local)')
    ap.add_argument('--supp-root', default=None,
                    help='root of mechanistic control tables (default: data/mechanistic_controls)')
    ap.add_argument('--check', action='store_true', help='check inputs and imports only')
    a = ap.parse_args()
    all_ids = list(MAIN) + list(SI)
    targets = all_ids if not a.only else [t.upper().replace('FIG', '') for t in a.only]
    unknown = [t for t in targets if t not in MAIN and t not in SI]
    if unknown:
        raise SystemExit(f'unknown figure id(s): {", ".join(unknown)}; valid ids: {", ".join(all_ids)}')
    import supp_sources as ss
    ss.set_root(a.supp_root)
    problems = check_inputs(targets, a.dwell_tag)
    if problems:
        raise SystemExit('Input check failed:\n  ' + '\n  '.join(problems))
    print('Input files verified; data root:', ROOT / 'data')
    out = Path(a.outdir)
    for t in targets:
        t0 = time.time()
        mod = importlib.import_module(MAIN.get(t) or SI[t])
        if a.check:
            print(f'checked {t} ({time.time() - t0:.1f} s)')
            continue
        target_dir = out if t in MAIN else out / 'si'
        if t == '4':
            mod.make(outdir=target_dir, formats=tuple(a.formats), tag=a.dwell_tag)
        else:
            mod.make(outdir=target_dir, formats=tuple(a.formats))
        print(f'drew {t} ({time.time() - t0:.1f} s)')


if __name__ == '__main__':
    main()

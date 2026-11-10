"""Readers for the mechanistic control and robustness experiments in data/mechanistic_controls/.

Only the stored fly-level and summary tables are used; nothing is re-simulated. Paired statistics are computed with
hdx.stats.describe_diff (fly-level percentile bootstrap, 10,000 resamples, seed 0).
"""
import os
import sys
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))
from hdx.stats import describe_diff  # noqa: E402

_ROOT = None
TIMES = (60, 120, 300, 600)
FILES = {
    'a1': 'heading_allocation/fly_level.csv', 'a1_family': 'heading_allocation/family.csv',
    'a1_scan': 'heading_allocation/resolution_scan.csv', 'a1_frac': 'heading_allocation/explained_fraction.csv',
    'a2': 'target_manipulation/fly_level.csv', 'a2_family': 'target_manipulation/family.csv',
    'a3_curves': 'gate_shapes/curves.csv', 'a3': 'gate_shapes/fly_level.csv',
    'a4_table': 'trajectory_stats/doseresp_table.csv', 'a4_tests': 'trajectory_stats/doseresp_tests.csv',
    'a5_despiked': 'spike_controls/families_despiked.csv', 'a5_clip': 'spike_controls/clip_sensitivity.csv',
    'a6': 'da_sensitivity/sensitivity.csv', 'a7': 'virtual_interventions/contrasts.csv',
    'a7_power': 'virtual_interventions/detectability.csv',
}
NEEDS = {'4': ['a1'], '5': ['a1', 'a2'], 'S7': ['a3_curves', 'a3', 'a6'], 'S5': ['a1', 'a2'],
         'S4': ['a4_table', 'a4_tests', 'a5_despiked', 'a5_clip', 'a7', 'a7_power']}


def set_root(path):
    global _ROOT
    _ROOT = Path(path).expanduser().resolve() if path else None


def root():
    if _ROOT is not None:
        return _ROOT
    env = os.environ.get('HD_SUPP_ROOT')
    return Path(env).expanduser().resolve() if env else ROOT / 'data' / 'mechanistic_controls'


def path(key):
    return root() / FILES[key]


def missing(fig_id):
    return [str(path(k)) for k in NEEDS.get(str(fig_id), []) if not path(k).exists()]


def table(key):
    p = path(key)
    if not p.exists():
        raise FileNotFoundError(f'{p} not found')
    return pd.read_csv(p, encoding='utf-8-sig')


def per_fly(df, rule, metric, cond='clean'):
    """Fly-level values (the four starts are already averaged in the fly_level tables)."""
    sub = df[(df['cond'] == cond) & (df['rule'] == rule)]
    if sub.empty:
        raise KeyError(f'no rows for rule={rule!r}, cond={cond!r}')
    return sub.groupby('fly')[metric].mean()


def _stats(d):
    d = d.dropna().sort_index()
    out = describe_diff(d.to_numpy())
    out['d'] = d
    return out


def diff(df, metric, b, a, cond_b='clean', cond_a=None):
    """Fly-paired difference b - a; negative values mean lower error under b."""
    return _stats(per_fly(df, b, metric, cond_b) - per_fly(df, a, metric, cond_a or cond_b))


def interaction(df, metric, b, a, cond1, cond2):
    """(b - a) under cond1 minus (b - a) under cond2, per fly."""
    d1 = per_fly(df, b, metric, cond1) - per_fly(df, a, metric, cond1)
    d2 = per_fly(df, b, metric, cond2) - per_fly(df, a, metric, cond2)
    return _stats(d1 - d2)


def mean_ci(values):
    r = describe_diff(np.asarray(values, float))
    return r['mean'], r['ci_low'], r['ci_high']


def ratio_ci(num, den, n_boot=10000, seed=0):
    """Ratio of fly-level means, flies resampled jointly (as for the recovered fraction)."""
    num, den = (np.asarray(x, float) for x in (num, den))
    rng = np.random.default_rng(seed)
    idx = rng.integers(0, len(num), size=(n_boot, len(num)))
    boots = num[idx].mean(axis=1) / den[idx].mean(axis=1)
    lo, hi = np.percentile(boots, [2.5, 97.5])
    return float(num.mean() / den.mean()), float(lo), float(hi)


def row(df, contrast, col='contrast', **cond):
    sub = df[df[col] == contrast]
    for k, v in cond.items():
        sub = sub[sub[k] == v]
    if len(sub) != 1:
        raise ValueError(f'expected one row for {contrast!r} {cond}, found {len(sub)}')
    return sub.iloc[0]

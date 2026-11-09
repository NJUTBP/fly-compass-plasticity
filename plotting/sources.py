"""Readers for the precomputed experiment outputs in data/.

Values are read directly from data/; no network simulation is run during plotting.
"""
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
DATA = ROOT / 'data'
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))
from hdx.stats import holm  # noqa: E402

P02 = {'calibrated': 'pi_comparison/calibrated', 'original': 'pi_comparison/baseline'}
P03 = {'main': 'cue_timing/main', 'acquired': 'cue_timing/acquired'}
P1_SUMMARY = 'map_maintenance/summary.csv'
P1_STRATEGIES = {'Fixed': ('', 0), 'DA': ('', 1), 'Mean match': ('_mean_matched', 1),
                 'Shifted DA': ('_dop_shift', 1), 'Low fixed': ('_const_low', 1),
                 'No plasticity': ('_zero_plasticity', 0)}
P1_CONTEXTS = ('visual_noise', 'weight_noise')
P1_CONTROLS = ('Fixed', 'Mean match', 'Shifted DA', 'Low fixed', 'No plasticity')


def rcsv(rel, member, **kw):
    return pd.read_csv(DATA / rel / member, encoding='utf-8-sig', **kw)


def rjson(rel, member):
    return json.loads((DATA / rel / member).read_text(encoding='utf-8-sig'))


def one(df, **cond):
    """The single row matching all conditions (floats compared with atol 1e-4)."""
    mask = pd.Series(True, index=df.index)
    for k, v in cond.items():
        if isinstance(v, float):
            mask &= np.isclose(df[k].astype(float), v, rtol=0, atol=1e-4)
        else:
            mask &= df[k] == v
    sub = df[mask]
    if len(sub) != 1:
        raise ValueError(f'expected exactly one row for {cond}, found {len(sub)}')
    return sub.iloc[0]


def p0_1():
    rel = 'path_integration'
    return {'gain': rcsv(rel, 'gain_summary.csv'), 'behavior': rcsv(rel, 'behavior_summary.csv'),
            'calib': {'dark': rjson(rel, 'calib_lin_x3_fast_dark.json'),
                      'uniform 0.25': rjson(rel, 'calib_lin_x3_fast_uniform0.25.json')}}


def p0_2(pi):
    return rcsv(P02[pi], 'rule_means.csv').set_index('rule'), rcsv(P02[pi], 'contrasts.csv')


def p0_2_eta_scale():
    """Learning-rate scale of the PI-comparison runs = --eta-scale default of experiments/pi_comparison.py."""
    import re
    txt = (ROOT / 'experiments' / 'pi_comparison.py').read_text(encoding='utf-8')
    m = re.search(r'"--eta-scale",\s*type=float,\s*default=([0-9.]+)', txt)
    if m is None:
        raise ValueError('--eta-scale default not found in pi_comparison.py')
    return float(m.group(1))


def suite(name):
    rel = f'map_formation/{name}'
    return rcsv(rel, 'rule_means.csv'), rcsv(rel, 'contrasts.csv')


def alloc_matching():
    return rcsv('map_formation/alloc', 'alloc_matching.csv', header=[0, 1], index_col=0)


def pinoise():
    rel = 'map_formation/pinoise'
    return (rcsv(rel, 'rule_means.csv'), rcsv(rel, 'noise_slopes.csv'), rcsv(rel, 'noise_slope_tests.csv'))


def noisecal():
    return pd.read_csv(DATA / 'map_formation' / 'pinoise' / 'noisecal_summary.csv', encoding='utf-8-sig')


def p0_3(setting):
    return rcsv(P03[setting], 'rmse_means.csv').set_index('rule'), rcsv(P03[setting], 'contrasts.csv')


def p1_seed_values():
    s = pd.read_csv(DATA / P1_SUMMARY)
    rows = []
    for ctx in P1_CONTEXTS:
        for lab, (suffix, k) in P1_STRATEGIES.items():
            sub = s[(s.experiment == ctx + suffix) & (s.k == k)].sort_values('seed')
            if len(sub) != 10:
                raise ValueError(f'map_maintenance {ctx}/{lab}: expected 10 seeds, found {len(sub)}')
            for r in sub.itertuples():
                rows.append({'context': ctx, 'strategy': lab, 'seed': int(r.seed), 'rmse_deg': float(r.rmse_deg),
                             'final_coverage': float(r.final_coverage),
                             'collapsed': int(pd.notna(r.collapse_time_s)),
                             'collapse_time_s': float(r.collapse_time_s) if pd.notna(r.collapse_time_s) else np.nan})
    return pd.DataFrame(rows)


def p1_paired_tests(raw):
    from scipy.stats import wilcoxon
    res = []
    for ctx in P1_CONTEXTS:
        wide = raw[raw.context == ctx].pivot(index='seed', columns='strategy', values='rmse_deg')
        for strat in P1_CONTROLS:
            d = (wide[strat] - wide['DA']).to_numpy()
            rng = np.random.default_rng(303)
            boot = rng.choice(d, size=(20000, len(d)), replace=True).mean(axis=1)
            lo, hi = np.quantile(boot, [0.025, 0.975])
            res.append({'context': ctx, 'contrast': f'{strat} \u2212 DA', 'mean_deg': d.mean(), 'ci_low': lo,
                        'ci_high': hi, 'p_wilcoxon': wilcoxon(d).pvalue, 'n_sim_seeds': len(d),
                        'n_control_worse': int((d > 0).sum())})
    out = pd.DataFrame(res)
    out['holm_p'] = holm(out.p_wilcoxon.to_numpy())
    return out


EXAMPLES = {'run': 'examples/fig1_example_run.npz', 'replay': 'examples/pi_replay_example.npz',
            'signals': 'examples/example_signals.npz'}


def examples(name):
    """Arrays saved by experiments/fig_examples.py for the illustration panels (fly f06, start 0 s)."""
    with np.load(DATA / EXAMPLES[name], allow_pickle=False) as z:
        return {k: z[k] for k in z.files}


def replay_windows():
    return pd.read_csv(DATA / 'examples' / 'pi_replay_windows.csv')

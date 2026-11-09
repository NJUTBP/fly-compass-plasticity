"""补充实验的统计工具。与 hdx.stats 一样以果蝇为独立单位。

tost_paired          配对差值的双单侧检验（TOST）；预设等效界为 ±0.5°。
                     “等效”仅指 90% CI 完全落在 (−δ, +δ) 内；p_TOST ≥ 0.05 时结论是“未能确立等效”，
                     与“差异不显著”是两回事，二者都不成立时判为“不确定”。
ratio_of_means       可解释比例 / 采样占比之类的比值：先在果蝇层面取差值，再取均值之比；果蝇层面 bootstrap。
spearman_exact       n ≤ 9 时枚举全部排列的精确 p（n = 8 时 40,320 种）。
cluster_boot_slope   跨 run 的回归斜率，以果蝇为簇的 bootstrap CI（同一果蝇的 4 个起点不当作独立样本）。
"""
import itertools

import numpy as np
from scipy import stats as sps

TOST_DELTA_DEG = 0.5
N_BOOT = 10000
BOOT_SEED = 0


def tost_paired(d, delta=TOST_DELTA_DEG, alpha=0.05):
    d = np.asarray(d, dtype=float)
    d = d[np.isfinite(d)]
    n = len(d)
    out = dict(tost_delta=float(delta), n=n)
    if n < 3:
        return {**out, "tost_p": np.nan, "equivalent": False}
    m = float(d.mean())
    se = float(d.std(ddof=1) / np.sqrt(n))
    df = n - 1
    if se == 0:
        p_lo = 0.0 if m > -delta else 1.0
        p_hi = 0.0 if m < delta else 1.0
        lo = hi = m
    else:
        p_lo = float(sps.t.sf((m + delta) / se, df))       # H0: μ ≤ −δ
        p_hi = float(sps.t.cdf((m - delta) / se, df))      # H0: μ ≥ +δ
        tc = float(sps.t.ppf(1 - alpha, df))
        lo, hi = m - tc * se, m + tc * se
    p = max(p_lo, p_hi)
    return {**out, "mean": m, "se": se, "df": df, "tost_p_lower": p_lo, "tost_p_upper": p_hi, "tost_p": p,
            "ci90_low": lo, "ci90_high": hi, "equivalent": bool(p < alpha),
            "min_equivalence_bound": float(max(abs(lo), abs(hi)))}


def ratio_of_means(num, den, n_boot=N_BOOT, seed=BOOT_SEED):
    """mean(num)/mean(den)，num、den 为同一批果蝇的配对值；返回估计、95% 百分位 CI 与分母变号的比例。"""
    num = np.asarray(num, dtype=float)
    den = np.asarray(den, dtype=float)
    ok = np.isfinite(num) & np.isfinite(den)
    num, den = num[ok], den[ok]
    n = len(num)
    if n < 2 or den.mean() == 0:
        return dict(estimate=np.nan, ci_low=np.nan, ci_high=np.nan, n=n, den_sign_flip_frac=np.nan)
    rng = np.random.default_rng(seed)
    idx = rng.integers(0, n, size=(n_boot, n))
    bn, bd = num[idx].mean(axis=1), den[idx].mean(axis=1)
    flip = float(np.mean(np.sign(bd) != np.sign(den.mean())))
    r = bn / np.where(bd == 0, np.nan, bd)
    lo, hi = np.nanpercentile(r, [2.5, 97.5])
    return dict(estimate=float(num.mean() / den.mean()), ci_low=float(lo), ci_high=float(hi), n=n,
                den_sign_flip_frac=flip)


def spearman_exact(x, y, max_exact=9, n_mc=200000, seed=BOOT_SEED):
    x = np.asarray(x, dtype=float)
    y = np.asarray(y, dtype=float)
    ok = np.isfinite(x) & np.isfinite(y)
    x, y = x[ok], y[ok]
    n = len(x)
    if n < 4:
        return dict(rho=np.nan, p_exact=np.nan, n=n, method="n<4")
    if np.ptp(x) == 0 or np.ptp(y) == 0:
        return dict(rho=np.nan, p_exact=np.nan, n=n, method="constant input")
    rx, ry = sps.rankdata(x), sps.rankdata(y)
    rho = float(np.corrcoef(rx, ry)[0, 1])
    if n <= max_exact:
        perms = np.array(list(itertools.permutations(range(n))))
        method = "exact"
    else:
        rng = np.random.default_rng(seed)
        perms = np.array([rng.permutation(n) for _ in range(n_mc)])
        method = f"monte_carlo_{n_mc}"
    ryp = ry[perms]
    rxc = rx - rx.mean()
    ryc = ryp - ry.mean()
    r = (ryc @ rxc) / (np.sqrt((rxc ** 2).sum()) * np.sqrt((ryc ** 2).sum(axis=1)))
    p = float(np.mean(np.abs(r) >= abs(rho) - 1e-12))
    return dict(rho=rho, p_exact=p, n=n, method=method)


def cluster_boot_slope(x, y, cluster, n_boot=N_BOOT, seed=BOOT_SEED):
    """y ~ a + b·x 的最小二乘斜率；CI 以簇（果蝇）为单位重抽样。"""
    x = np.asarray(x, float)
    y = np.asarray(y, float)
    cl = np.asarray(cluster)
    ok = np.isfinite(x) & np.isfinite(y)
    x, y, cl = x[ok], y[ok], cl[ok]
    if len(x) < 3:
        return dict(slope=np.nan, intercept=np.nan, ci_low=np.nan, ci_high=np.nan, r=np.nan, n=len(x))
    b, a = np.polyfit(x, y, 1)
    groups = [np.where(cl == c)[0] for c in np.unique(cl)]
    rng = np.random.default_rng(seed)
    bs = []
    for _ in range(n_boot):
        pick = np.concatenate([groups[i] for i in rng.integers(0, len(groups), len(groups))])
        if np.ptp(x[pick]) > 0:
            bs.append(np.polyfit(x[pick], y[pick], 1)[0])
    lo, hi = np.percentile(bs, [2.5, 97.5]) if bs else (np.nan, np.nan)
    return dict(slope=float(b), intercept=float(a), ci_low=float(lo), ci_high=float(hi),
                r=float(np.corrcoef(x, y)[0, 1]), n=int(len(x)), n_clusters=len(groups))


def boot_mean_ci(d, n_boot=N_BOOT, seed=BOOT_SEED):
    d = np.asarray(d, float)
    d = d[np.isfinite(d)]
    if len(d) < 2:
        return (np.nan, np.nan)
    rng = np.random.default_rng(seed)
    b = rng.choice(d, size=(n_boot, len(d))).mean(axis=1)
    return tuple(float(v) for v in np.percentile(b, [2.5, 97.5]))

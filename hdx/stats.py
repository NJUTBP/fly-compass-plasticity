"""配对统计：以果蝇为单位，先在单位内平均，再做配对比较。

统计指标包括：
  p_t      单样本 t 检验（对果蝇层面的差值），不受 n=8 时精确检验的下限约束
  dz       配对效应量 Cohen's d_z = mean(d)/sd(d)
  p_perm   精确符号翻转置换检验（对均值；n ≤ 16 时枚举 2^n 种）
说明：n=8 时 Wilcoxon 与符号翻转的最小双侧 p 都是 2/256 = 0.0078。Holm 族里有 k 个检验时，
最小可达的校正 p 是 k×0.0078，k ≥ 7 时永远到不了 0.05。因此确认性检验族须 ≤ 3 个比较，
或以 p_t 为主检验、以 Wilcoxon 与方向一致数作稳健性报告（须在运行前写进实验卡）。
"""
import itertools

import numpy as np


def _exact_signflip(d):
    d = np.asarray(d, dtype=float)
    n = len(d)
    if n == 0 or n > 16:
        return np.nan
    obs = abs(d.mean())
    signs = np.array(list(itertools.product([-1.0, 1.0], repeat=n)))
    null = np.abs((signs * d).mean(axis=1))
    return float(np.mean(null >= obs - 1e-12))


def describe_diff(d, n_boot=10000, seed=0):
    """一组果蝇层面的差值 d → 均值、方向数、bootstrap CI、Wilcoxon、t、d_z、置换 p。"""
    d = np.asarray(d, dtype=float)
    d = d[~np.isnan(d)]
    out = {"n": int(len(d)), "mean": float(d.mean()) if len(d) else np.nan,
           "n_neg": int((d < 0).sum()), "n_pos": int((d > 0).sum())}
    if len(d) > 1:
        rng = np.random.default_rng(seed)
        boots = rng.choice(d, size=(n_boot, len(d))).mean(axis=1)
        out["ci_low"], out["ci_high"] = (float(x) for x in np.percentile(boots, [2.5, 97.5]))
        sd = d.std(ddof=1)
        out["dz"] = float(d.mean() / sd) if sd > 0 else np.nan
    try:
        from scipy.stats import ttest_1samp, wilcoxon
        out["p_wilcoxon"] = float(wilcoxon(d).pvalue) if len(d) >= 5 and np.any(d != 0) else np.nan
        out["p_t"] = float(ttest_1samp(d, 0.0).pvalue) if len(d) >= 3 and d.std() > 0 else np.nan
    except Exception:  # noqa: BLE001
        out["p_wilcoxon"] = np.nan
        out["p_t"] = np.nan
    out["p_perm"] = _exact_signflip(d) if len(d) >= 3 else np.nan
    return out


def paired(df, unit, cond, value, a, b, n_boot=10000, seed=0):
    """b − a。df 为长表；先按 (unit, cond) 平均其余因素（如窗口）。"""
    m = df.groupby([unit, cond])[value].mean().unstack(cond)
    if a not in m or b not in m:
        return None
    m = m[[a, b]].dropna()
    d = (m[b] - m[a]).to_numpy(dtype=float)
    return {"contrast": f"{b} − {a}", "metric": value, **describe_diff(d, n_boot, seed)}


def holm(pvals):
    p = np.asarray(pvals, dtype=float)
    out = np.full_like(p, np.nan)
    ok = ~np.isnan(p)
    idx = np.argsort(p[ok])
    q = p[ok][idx] * (ok.sum() - np.arange(ok.sum()))
    q = np.minimum(np.maximum.accumulate(q), 1.0)
    tmp = np.empty_like(q)
    tmp[idx] = q
    out[ok] = tmp
    return out


def per_unit_slope(df, unit, x, y):
    """每个单位（果蝇）内 y 对 x 的最小二乘斜率 → 果蝇层面的斜率数组（用于剂量—反应检验）。"""
    out = []
    for _, sub in df.groupby(unit):
        sub = sub.dropna(subset=[x, y])
        if sub[x].nunique() >= 2:
            out.append(float(np.polyfit(sub[x].to_numpy(float), sub[y].to_numpy(float), 1)[0]))
    return np.array(out)

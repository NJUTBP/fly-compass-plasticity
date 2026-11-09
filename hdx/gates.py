"""补充实验的学习率门控（A1、A3、A6、A7）。不改 signals.build_rate 的任何既有规则。

所有门控都是“全局”门控：同一时刻所有 R 通道得到相同的 η(t)，因此只需要每步的 η（内核的 eta 参数），
不使用按 R 通道组织的 local_gate（那是 Alloc 的通道乘子）。最后统一按 Eq. (6) 缩放到共同预算：
    c_x = Σ_b mean_b(η_DA)·O_b / Σ_b mean_b(x)·O_b，O_b = Σ_j p_jb（每 10 ms bin 末尾的突触前项之和）。

时间约定（与内核一致）：第 t 步的突触前项来自上一步末尾的线索位置 mu[t−1]（t=0 时为起点），
因此“第 t 步所在的朝向”取 mu[t−1]；朝向按 Δψ 分箱，箱中心为 kΔψ（k = 0…K−1），0°/360° 环形。

A1  heading_alloc_rate  Alloc-ψ：η(t) = c·f_{k(t)}，f_k ∝ A_k/O_k（来源门控在该朝向箱内的平均值），
                          A_k = Σ_t η_src(t)·1[k(t)=k]，O_k = Σ_t 1[k(t)=k]（按积分步计）；uniform=True 时 f_k ∝ 1/O_k。
                          按中位数归一、上限 50、O_k 低于最大值 0.1% 的箱置零（与 Alloc 的写法相同），并逐项记录。
    cell_shuffle        区内打乱：在“Δψ 朝向箱 × win 秒时间窗”的每个格子内，随机置换每个积分步的门控值。
                          逐步置换保证每个格子（因而每个朝向箱、每个时间窗）的门控总量与取值多重集精确不变；
                          50 ms 块置换会把快速扫过的门控量集中到块中心朝向，系统性增大驻留分量，故不用。
A3  vpow / vsat         |v|^α 与 min(|v|/v_s, 1)（v_s 固定，不像旧 speed 规则那样按 DA 的均值与峰值求解）。
A6  dopamine_param      Eq. (5) 的参数化版本；默认参数时与 inputs.dopamine 逐位相同（tests/test_gates.py）。
A7  opto_*              停顿门控、转弯门控与在 DA_k10 上叠加 +50% 停顿/转弯锁定的额外门控（匹配或不匹配预算）。
"""
import re
import zlib

import numpy as np

from .jit import jit
from .params import BIN, DT
from .signals import bin_means

SEED_BASE = 20261023          # 补充实验随机数的固定基数
DA_DEFAULT = dict(Vmax=0.19, Km=1.3, lam_max=0.09, beta=1.1, z0=0.5, zgain=0.73)


def run_seed(fly_idx, start_s, rule, extra=0):
    """每个 run 的确定性随机种子：只依赖 (基数, 果蝇序号, 起点, 规则名, extra)，与运行顺序、进程无关。"""
    key = [SEED_BASE, int(fly_idx), int(round(float(start_s) * 1000)), zlib.crc32(rule.encode("utf-8")), int(extra)]
    return np.random.SeedSequence(key), key


# ------------------------------------------------------------------ 朝向与预算
def step_heading_deg(mu, start_rad=np.pi):
    """第 t 步突触前项所对应的线索位置（度，[0,360)）：t≥1 为 mu[t−1]，t=0 为起点。"""
    mu = np.asarray(mu, dtype=float)
    return np.degrees(np.concatenate(([float(start_rad)], mu[:-1]))) % 360.0


def heading_bins(h_deg, dpsi):
    """朝向箱：中心为 kΔψ，k = floor(h/Δψ + 1/2) mod K；要求 360/Δψ 为整数。"""
    K = int(round(360.0 / dpsi))
    if abs(K * dpsi - 360.0) > 1e-9:
        raise ValueError(f"360/Δψ 必须是整数，Δψ = {dpsi}")
    k = np.floor(np.asarray(h_deg, dtype=float) / dpsi + 0.5).astype(np.int64) % K
    return k, K


def eq6_ref(da, opp, bin_steps=BIN):
    """共同预算：Σ_b mean_b(η_DA)·O_b（η_DA 为慢速 DA 学习率，已乘学习率尺度 s）。"""
    return float(np.dot(bin_means(da, bin_steps), opp))


def eq6_scale(x, ref, opp, bin_steps=BIN):
    got = float(np.dot(bin_means(x, bin_steps), opp))
    return (ref / got if got > 0 else 0.0), got


def budget_match(x, da, opp, bin_steps=BIN):
    """按 Eq. (6) 缩放；返回 (η, scale, 相对预算误差)。相对误差应在 1e-12 量级，否则说明计算有误。"""
    ref = eq6_ref(da, opp, bin_steps)
    scale, _ = eq6_scale(x, ref, opp, bin_steps)
    eta = np.ascontiguousarray(np.asarray(x, dtype=float) * scale)
    got2 = float(np.dot(bin_means(eta, bin_steps), opp))
    return eta, scale, (abs(got2 - ref) / ref if ref > 0 else float("nan"))


def channel_opportunity(eta, pre, bin_steps=BIN):
    """每个 R 的名义学习机会 Σ_b mean_b(η)·p_jb（与 Alloc 的匹配口径相同）。"""
    return (bin_means(eta, bin_steps)[:, None] * pre).sum(axis=0)


def heading_mass(eta, k, K):
    """每个朝向箱内的积分门控量 Σ_t η(t)·1[k(t)=k]（按积分步）。"""
    return np.bincount(k, weights=np.asarray(eta, dtype=float), minlength=K)


def rel_l1(a, b):
    a, b = np.asarray(a, float), np.asarray(b, float)
    return float(np.sum(np.abs(a - b)) / max(np.sum(np.abs(b)), 1e-300))


# ------------------------------------------------------------------ A1：朝向分配与区内打乱
def heading_alloc_rate(src_eta, h_deg, dpsi, da, opp, pre=None, *, uniform=False, cap=50.0, min_frac=1e-3):
    """Alloc-ψ（src_eta 为已预算匹配的来源门控，每步）或 Alloc-ψ-uniform（uniform=True，src_eta 只用于诊断）。"""
    src_eta = np.asarray(src_eta, dtype=float)
    k, K = heading_bins(h_deg, dpsi)
    O = np.bincount(k, minlength=K).astype(float)                       # 恒定门控下的名义机会（步数）
    A = heading_mass(src_eta, k, K)                                     # 来源门控的朝向分配
    kept = O > min_frac * O.max()
    raw = (1.0 / np.maximum(O, 1e-12)) if uniform else A / np.maximum(O, 1e-12)
    med = float(np.median(raw[kept])) if kept.any() else 1.0
    g = raw / max(med, 1e-300)
    f = np.where(kept, np.clip(g, 0.0, cap), 0.0)
    x = f[k]
    eta, scale, berr = budget_match(x, da, opp)
    M = heading_mass(eta, k, K)
    info = dict(dpsi=float(dpsi), K=K, uniform=bool(uniform), budget_rel_error=berr, scale=scale,
                n_bins_visited=int((O > 0).sum()), n_bins_kept=int(kept.sum()),
                n_bins_zeroed=int(((O > 0) & ~kept).sum()),
                zeroed_src_mass_frac=float(A[~kept].sum() / max(A.sum(), 1e-300)),
                capped_bins_frac=float(np.mean(g[kept] >= cap)) if kept.any() else float("nan"),
                capped_src_mass_frac=float(A[kept & (g >= cap)].sum() / max(A.sum(), 1e-300)),
                gain_min=float(f[kept].min()) if kept.any() else float("nan"),
                gain_max=float(f[kept].max()) if kept.any() else float("nan"),
                occ_min_s=float(O[O > 0].min() * DT) if (O > 0).any() else float("nan"),
                occ_median_s=float(np.median(O[O > 0]) * DT) if (O > 0).any() else float("nan"),
                occ_max_s=float(O.max() * DT))
    if uniform:
        Mk = M[kept]
        info["uniform_mass_cv"] = float(Mk.std() / max(Mk.mean(), 1e-300)) if kept.any() else float("nan")
    else:
        info["heading_alloc_l1_vs_src"] = rel_l1(M, A)
        info["heading_alloc_shape_l1_vs_src"] = rel_l1(M / max(M.sum(), 1e-300), A / max(A.sum(), 1e-300))
    if pre is not None:
        info["channel_alloc_l1_vs_src"] = rel_l1(channel_opportunity(eta, pre), channel_opportunity(src_eta, pre))
    return eta, info


def cell_shuffle(src_eta, h_deg, dpsi, win_s, rng, da, opp, pre=None, dt=DT):
    """区内打乱：(Δψ 朝向箱 × win_s 秒时间窗) 每个格子内逐积分步随机置换门控值，再按 Eq. (6) 缩放。"""
    src_eta = np.asarray(src_eta, dtype=float)
    T = len(src_eta)
    k, K = heading_bins(h_deg, dpsi)
    win_steps = int(round(win_s / dt))
    cell = (np.arange(T, dtype=np.int64) // win_steps) * K + k
    order_time = np.lexsort((np.arange(T), cell))            # 按 (格子, 时间)
    order_rand = np.lexsort((rng.random(T), cell))           # 按 (格子, 随机键)：每个格子内的均匀随机置换
    y = np.empty(T)
    y[order_time] = src_eta[order_rand]
    eta, scale, berr = budget_match(y, da, opp)
    ncell = int(cell.max()) + 1
    s_src = np.bincount(cell, weights=src_eta, minlength=ncell)
    s_new = np.bincount(cell, weights=y, minlength=ncell)
    info = dict(dpsi=float(dpsi), win_s=float(win_s), K=K, budget_rel_error=berr, scale=scale,
                n_cells_used=int((np.bincount(cell, minlength=ncell) > 0).sum()),
                cell_sum_max_rel_dev=float(np.max(np.abs(s_new - s_src)) / max(np.abs(s_src).max(), 1e-300)),
                values_multiset_equal=bool(np.array_equal(np.sort(y), np.sort(src_eta))),
                heading_alloc_l1_vs_src=rel_l1(heading_mass(eta, k, K), heading_mass(src_eta, k, K)))
    if pre is not None:
        info["channel_alloc_l1_vs_src"] = rel_l1(channel_opportunity(eta, pre), channel_opportunity(src_eta, pre))
    return eta, info


# ------------------------------------------------------------------ A3：门控形状族
def vpow(v, alpha):
    """|v|^α（α = 0 时恒为 1，即 Fixed）。"""
    a = np.abs(np.asarray(v, dtype=float))
    return np.ones_like(a) if float(alpha) == 0.0 else a ** float(alpha)


def vsat(v, vs):
    """有界速度门控 min(|v|/v_s, 1)，v_s 固定（°/s）。"""
    return np.minimum(np.abs(np.asarray(v, dtype=float)) / float(vs), 1.0)


# ------------------------------------------------------------------ A6：参数化的多巴胺样门控
@jit
def _dopamine_p(v_deg, dt, speedup, Vmax, Km, lam_max, beta, z0, zgain):
    n = v_deg.shape[0]
    D = np.zeros(n)
    lam0 = lam_max / (1 + np.exp(-beta * (0 - z0)))
    for t in range(1, n):
        R = zgain * abs(v_deg[t - 1] / 180 * np.pi)
        up = (Vmax * D[t - 1]) / (Km + D[t - 1])
        rel = lam_max / (1 + np.exp(-beta * (R - z0))) - lam0
        D[t] = D[t - 1] + speedup * (-up + rel) * dt
    return D


def dopamine_param(v_deg, dt=DT, burn_in=None, speedup=1.0, **params):
    """D(t)，Eq. (5)；params 覆盖 DA_DEFAULT。全部默认时与 hdx.inputs.dopamine 逐位相同。"""
    p = {**DA_DEFAULT, **params}
    unknown = set(params) - set(DA_DEFAULT)
    if unknown:
        raise KeyError(f"未知 DA 参数 {sorted(unknown)}")
    v = np.ascontiguousarray(v_deg, dtype=float)
    args = (float(dt), float(speedup), float(p["Vmax"]), float(p["Km"]), float(p["lam_max"]), float(p["beta"]),
            float(p["z0"]), float(p["zgain"]))
    if burn_in is not None and len(burn_in):
        full = np.ascontiguousarray(np.concatenate([burn_in, v]))
        return _dopamine_p(full, *args)[len(burn_in):]
    return _dopamine_p(v, *args)


def dopamine_steady_param(v_deg, **params):
    """稳态 D_ss(|v|) = K_m·rel/(V_max − rel)（rel 截到 [0, V_max(1−1e-6)]）。"""
    p = {**DA_DEFAULT, **params}
    R = p["zgain"] * np.abs(np.asarray(v_deg, dtype=float)) / 180 * np.pi
    lam0 = p["lam_max"] / (1 + np.exp(-p["beta"] * (0 - p["z0"])))
    rel = np.clip(p["lam_max"] / (1 + np.exp(-p["beta"] * (R - p["z0"]))) - lam0, 0.0, p["Vmax"] * (1 - 1e-6))
    return p["Km"] * rel / (p["Vmax"] - rel)


def tau_D(speedup=1.0, **params):
    """低浓度时的时间常数 τ_D = K_m/(k·V_max)（论文 2.5 节的定义）。"""
    p = {**DA_DEFAULT, **params}
    return p["Km"] / (float(speedup) * p["Vmax"])


def powerlaw_fit_Dss(v_deg_samples, lo=10.0, hi=None, **params):
    """把 D_ss(|v|) 在常见速度范围内按样本加权拟合成幂律 D ∝ |v|^α_eff（对数–对数最小二乘）。
    样本为运动中的 |v|（≥ lo），上限默认取其 99% 分位数；返回 (α_eff, 截距, 使用的速度范围, R²)。"""
    s = np.abs(np.asarray(v_deg_samples, dtype=float))
    s = s[s >= lo]
    if hi is None:
        hi = float(np.quantile(s, 0.99)) if len(s) else lo * 10
    s = s[s <= hi]
    y = dopamine_steady_param(s, **params)
    ok = y > 0
    X, Y = np.log(s[ok]), np.log(y[ok])
    A = np.vstack([X, np.ones_like(X)]).T
    coef, *_ = np.linalg.lstsq(A, Y, rcond=None)
    pred = A @ coef
    r2 = 1 - np.sum((Y - pred) ** 2) / max(np.sum((Y - Y.mean()) ** 2), 1e-300)
    return float(coef[0]), float(coef[1]), (float(lo), float(hi)), float(r2)


# ------------------------------------------------------------------ A7：虚拟光遗传门控
def pause_gate(v, thr=10.0):
    return (np.abs(np.asarray(v, dtype=float)) < float(thr)).astype(float)


def move_gate(v, thr=10.0):
    return (np.abs(np.asarray(v, dtype=float)) > float(thr)).astype(float)


def da_plus_extra(da_matched, extra_shape, frac, opp, bin_steps=BIN):
    """在已按预算匹配的 DA 门控上叠加形状为 extra_shape（0/1）的额外门控，额外量 = frac × DA 的名义机会
    （Eq. (6) 的口径 Σ_b mean_b(η)·O_b）。返回未再缩放的总门控与额外分量的缩放系数。"""
    base = float(np.dot(bin_means(da_matched, bin_steps), opp))
    e = float(np.dot(bin_means(extra_shape, bin_steps), opp))
    c = frac * base / e if e > 0 else 0.0
    return np.ascontiguousarray(np.asarray(da_matched, float) + c * np.asarray(extra_shape, float)), c


# ------------------------------------------------------------------ 通用诊断（不需要网络模拟）
def n_eff_channels(eta, pre, bin_steps=BIN, min_frac=1e-3):
    """每个 R 的有效样本数 N_eff,j = (Σ_b r_jb)² / Σ_b r_jb²，r_jb = mean_b(η)·p_jb；返回跨通道中位数与全部值。"""
    r = bin_means(eta, bin_steps)[:, None] * pre
    s1 = r.sum(axis=0)
    s2 = (r ** 2).sum(axis=0)
    ok = s1 > min_frac * s1.max()
    ne = np.where(ok, s1 ** 2 / np.maximum(s2, 1e-300), np.nan)
    return float(np.nanmedian(ne)), ne


def autocorr_time(x_bin, max_lag=2000):
    """10 ms bin 序列的自相关首次低于 1/e 的滞后（秒）。"""
    x = np.asarray(x_bin, float) - np.mean(x_bin)
    var = float(np.dot(x, x))
    if var <= 0:
        return float("nan")
    n = len(x)
    nfft = 1 << int(np.ceil(np.log2(2 * n)))
    f = np.fft.rfft(x, nfft)
    ac = np.fft.irfft(f * np.conj(f), nfft)[:min(max_lag, n)] / var
    below = np.where(ac < np.exp(-1))[0]
    return float(below[0] * BIN * DT) if len(below) else float("nan")


def speed_mass_fractions(eta, v, opp, edges=(10.0, 60.0), bin_steps=BIN):
    """名义学习机会（Eq. 6 口径）在慢/中/快速 10 ms bin 中的占比（分档同论文：<10、10–60、≥60 °/s）。"""
    nom = bin_means(eta, bin_steps) * opp
    s = bin_means(np.abs(v), bin_steps)
    lab = np.searchsorted(np.asarray(edges, float), s, side="right")
    tot = max(nom.sum(), 1e-300)
    return {f"nominal_frac_{n}": float(nom[lab == i].sum() / tot) for i, n in enumerate(("slow", "mid", "fast"))}


RULE_PATTERNS = {
    "apsi": re.compile(r"^apsi_(?P<src>.+)_d(?P<dpsi>\d+(?:\.\d+)?)$"),
    "apsiuni": re.compile(r"^apsiuni_d(?P<dpsi>\d+(?:\.\d+)?)$"),
    "shuf": re.compile(r"^shuf_(?P<src>.+?)(?:_d(?P<dpsi>\d+(?:\.\d+)?))?(?:_w(?P<win>\d+(?:\.\d+)?))?$"),
    "vpow": re.compile(r"^vpow(?P<alpha>\d+(?:\.\d+)?)$"),
    "vsat": re.compile(r"^vsat(?P<vs>\d+(?:\.\d+)?)$"),
    "dap": re.compile(r"^DAk(?P<k>\d+(?:\.\d+)?)_(?P<par>Vmax|lam|beta|z0|Km)(?P<val>\d+(?:\.\d+)?)$"),
    "pause": re.compile(r"^pause(?P<thr>\d+(?:\.\d+)?)$"),
    "daextra": re.compile(r"^DA_k10_(?P<kind>pp|tp)(?P<pct>\d+)(?P<mode>[mu])$"),
    "dascale": re.compile(r"^DA_k10_x(?P<f>\d+(?:\.\d+)?)u$"),
}
DAP_KEY = {"Vmax": "Vmax", "lam": "lam_max", "beta": "beta", "z0": "z0", "Km": "Km"}


def classify(rule):
    """返回 (类别, 参数 dict) 或 (None, {})（旧规则交给 signals.build_rate / alloc_rate）。"""
    for kind, pat in RULE_PATTERNS.items():
        m = pat.fullmatch(rule)
        if m:
            return kind, {k: v for k, v in m.groupdict().items() if v is not None}
    return None, {}

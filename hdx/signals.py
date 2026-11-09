"""学习率信号与“突触前学习机会”匹配。
 
匹配口径（第 6.3 节）：所有非零规则都缩放到与 DA 相同的 Σ_bin mean_bin(η)·opp_bin，
opp_bin = Σ_j σ[60(g_j−0.78)]（该 10 ms 内可塑通道的突触前门控总和，含可见度）。
 
规则名 = 基础规则 + 可选修饰（从左到右依次作用，最后统一做预算匹配）。
  基础规则
    none / fixed / const_low / DA / DA_k<k> / speed / oracle / precision / fixed_map / DA_map   含义同前
    vabs        η ∝ |v|，瞬时、不封顶（Fisher et al. 2022 模型的写法）
    v2          η ∝ v²（Kim et al. 2019 的写法）
    Dss         DA 方程的稳态 D_ss(|v|)/2.1，瞬时（相当于 DA_k→∞；与 speed 的区别是不封顶、保留分级）
    move<thr>   |v| > thr (deg/s) 时为 1，否则 0（只排除静止期，不区分快慢）
  修饰
    _lp<tau>    因果指数低通，时间常数 tau 秒（给瞬时规则加动力学，如 vabs_lp0.7）
    _s<sec>     循环平移 sec 秒，正 = 延后（如 DA_k10_s30、DA_k10_s-0.5）
  旧名称（DA_s30、DA_k10、fixed_map_s15 …）的含义与数值不变。
 
“分配”对照（alloc_eq、alloc_<规则>）需要每个 R 的局部门控，由实验脚本实现，见 experiments/map_formation.py。
"""
import re
 
import numpy as np
 
from .params import BIN, DT
 
_MOD = re.compile(r"_(s|lp)(-?\d+(?:\.\d+)?)$")
_LEGACY_MAPSHIFT = re.compile(r"^fixed_map_s(-?\d+(?:\.\d+)?)$")
 
 
def bin_means(x, bin_steps=BIN):
    x = np.asarray(x, dtype=float)
    nb = -(-len(x) // bin_steps)
    pad = nb * bin_steps - len(x)
    if pad:
        x = np.concatenate([x, np.full(pad, x[-1])])
    return x.reshape(nb, bin_steps).mean(axis=1)
 
 
def per_step(x_bin, T, bin_steps=BIN):
    return np.ascontiguousarray(np.repeat(np.asarray(x_bin, dtype=float), bin_steps)[:T])
 
 
def presyn_opportunity(g_bins, s_vis_at=60.0, s_vis_0=0.78):
    """g_bins: (nbin, n) 每个 10 ms 末尾的视觉活动 → 每个 bin 的突触前门控总和。"""
    return (1 / (1 + np.exp(-s_vis_at * (g_bins - s_vis_0)))).sum(axis=1)
 
 
def presyn_gate(g_bins, s_vis_at=60.0, s_vis_0=0.78):
    """每个 bin、每个 R 的突触前门控 (nbin, n)。"""
    return 1 / (1 + np.exp(-s_vis_at * (g_bins - s_vis_0)))
 
 
def speed_gate(v, mean, peak):
    """有界速度门控 x = peak·min(|v|/v_s, 1)，二分求 v_s 使 mean(x)=mean。"""
    s = np.abs(np.asarray(v, dtype=float))
    target = mean / max(peak, 1e-20)
    lo, hi = 1e-6, max(1.0, float(s.max()) * 30)
    for _ in range(80):
        mid = 0.5 * (lo + hi)
        if np.mean(np.minimum(s / mid, 1.0)) > target:
            lo = mid
        else:
            hi = mid
    return peak * np.minimum(s / (0.5 * (lo + hi)), 1.0)
 
 
def dopamine_steady(v_deg):
    """DA 方程（hdx.inputs._dopamine）的稳态解 D_ss(|v|)：0.19·D/(1.3+D) = rel(R)。"""
    R = 0.73 * np.abs(np.asarray(v_deg, dtype=float)) / 180 * np.pi
    lam0 = 0.09 / (1 + np.exp(-1.1 * (0 - 0.5)))
    rel = 0.09 / (1 + np.exp(-1.1 * (R - 0.5))) - lam0
    rel = np.clip(rel, 0.0, 0.189)
    return 1.3 * rel / (0.19 - rel)
 
 
def parse_rule(rule):
    """'vabs_lp0.7_s-0.5' → ('vabs', [('lp', 0.7), ('s', -0.5)])。"""
    base, mods = rule, []
    while True:
        m = _MOD.search(base)
        if not m:
            break
        mods.insert(0, (m.group(1), float(m.group(2))))
        base = base[:m.start()]
    return base, mods
 
 
def speedup_needed(rule):
    """规则需要的 DA 加速倍数（字符串，作 da_alt 的键），不需要时为 None。"""
    base, _ = parse_rule(rule)
    m = re.fullmatch(r"DA_k(\d+(?:\.\d+)?)", base)
    return m.group(1) if m else None
 
 
def _lowpass(x, tau, dt, x_burn=None):
    from scipy.signal import lfilter, lfilter_zi
    a = 1.0 - np.exp(-dt / float(tau))
    b, A = [a], [1.0, -(1.0 - a)]
    if x_burn is not None and len(x_burn):
        full = np.concatenate([x_burn, x])
        y = lfilter(b, A, full, zi=lfilter_zi(b, A) * full[0])[0]
        return y[len(x_burn):]
    return lfilter(b, A, x, zi=lfilter_zi(b, A) * x[0])[0]
 
 
_V_BASES = ("vabs", "v2", "Dss")
 
 
def _v_base(base, v):
    if base == "vabs":
        return np.abs(v)
    if base == "v2":
        return np.asarray(v, dtype=float) ** 2
    if base == "Dss":
        return dopamine_steady(v) / 2.1
    m = re.fullmatch(r"move(\d+(?:\.\d+)?)", base)
    if m:
        return (np.abs(v) > float(m.group(1))).astype(float)
    return None
 
 
RULE_HELP = {
    "none": "不学习",
    "fixed": "常数学习率，突触前机会与 DA 匹配",
    "DA": "原模型 D(t)/2.1",
    "DA_k<倍数>": "DA 动力学加快若干倍（稳态相同；DA_k10 时间常数约 0.7 s）",
    "speed": "有界速度门控，均值与峰值与 DA 匹配后再按机会匹配（近似“动/不动”二值）",
    "vabs": "η ∝ |v|（Fisher 2022）",
    "v2": "η ∝ v²（Kim 2019）",
    "Dss": "DA 稳态 D_ss(|v|)，瞬时",
    "move<阈值>": "|v| > 阈值时为 1",
    "const_low": "匹配后常数的 1/3（不匹配，用来排除“少学就好”）",
    "oracle": "只在 valid 时段学习（实验者知道标签；理想上界）",
    "precision": "按视觉噪声精度加权（blur 场景的理想上界）",
    "fixed_map / DA_map": "乘以已学地图的预测一致性门控",
    "<规则>_s<秒>": "循环平移（正 = 延后，可为负与小数）",
    "<规则>_lp<秒>": "因果低通",
}
 
 
def build_rate(rule, da, v, opp_bin, *, valid=None, precision=None, gate_bin=None, low_frac=1 / 3,
               da_alt=None, v_burn=None, dt=DT, bin_steps=BIN):
    """返回 (每步学习率, 信息 dict)。da = D(t)/2.1（每步）；da_alt = {"10": 加快 10 倍的 D/2.1, ...}，
    缺少时用 v（与 v_burn 预热）现算。v_burn：窗口之前的一段角速度，只用于 _lp 与 DA_k 的预热。"""
    T = len(da)
    ref = float(np.dot(bin_means(da, bin_steps), opp_bin))
    info = {"rule": rule, "budget_ref": ref}
    if rule == "none":
        return np.zeros(T), {**info, "scale": 0.0, "mean_eta": 0.0, "peak_eta": 0.0}
    m_legacy = _LEGACY_MAPSHIFT.match(rule)
    if m_legacy:                                   # 兼容写法：门控按 bin 平移
        g = np.roll(np.asarray(gate_bin, dtype=float), int(round(float(m_legacy.group(1)) / (dt * bin_steps))))
        x = per_step(g, T, bin_steps)
        base, mods = "fixed_map", []
    else:
        base, mods = parse_rule(rule)
        x_burn = None
        if base in ("fixed", "const_low"):
            x = np.ones(T)
        elif base == "DA":
            x = np.array(da, dtype=float)
        elif base.startswith("DA_k"):
            key = speedup_needed(base)
            if key is None:
                raise ValueError(f"无法解析 {rule!r}")
            if da_alt and key in da_alt:
                x = np.array(da_alt[key], dtype=float)
            else:
                from .inputs import dopamine
                x = dopamine(v, burn_in=v_burn, speedup=float(key)) / 2.1
        elif base == "speed":
            x = speed_gate(v, float(np.mean(da)), float(np.max(da)))
        elif _v_base(base, np.zeros(1)) is not None:
            x = _v_base(base, v)
            if v_burn is not None and len(v_burn):
                x_burn = _v_base(base, v_burn)
        elif base == "oracle":
            x = np.asarray(valid, dtype=float).copy()
        elif base == "precision":
            x = np.asarray(precision, dtype=float).copy()
        elif base in ("fixed_map", "DA_map"):
            x = per_step(np.asarray(gate_bin, dtype=float), T, bin_steps) * (da if base == "DA_map" else 1.0)
        else:
            raise ValueError(f"未知规则 {rule!r}；可选：{', '.join(RULE_HELP)}")
        for kind, val in mods:
            if kind == "lp":
                x = _lowpass(x, val, dt, x_burn)
                x_burn = None
            elif kind == "s":
                x = np.roll(x, int(round(val / dt)))
    got = float(np.dot(bin_means(x, bin_steps), opp_bin))
    scale = ref / got if got > 0 else 0.0
    x = x * scale
    if base == "const_low":
        x = x * low_frac
    x = np.ascontiguousarray(x)
    return x, {**info, "scale": scale, "mean_eta": float(x.mean()), "peak_eta": float(x.max())}
 
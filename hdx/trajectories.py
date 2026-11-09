"""轨迹预处理变体与输入统计。

处理顺序与 inputs.fly_velocity 相同：rad/s → °/s（50 ms 原始采样）→ [去尖峰] → 线性插值到 dt →
保留两位小数 → 限幅。variant = "orig" 时直接返回 inputs.fly_velocity（逐位相同的同一数组）。

尖峰判据（阈值 400、300 °/s）：
  规则 A（孤立突跳）：连续 1–2 个采样 |v| > 400，且段内每个采样的 |v| 都比前、后相邻采样的 |v| 高出 300 以上。
  规则 B（反向双跳）：采样 k 满足 |v_k − v_{k−1}| > 300、|v_{k+1} − v_k| > 300 且两次跳变方向相反。
  命中的采样用最近的未命中采样做线性插值替换。
"""
import re

import numpy as np
from scipy.interpolate import interp1d

from .inputs import FLIES, FLY_FILES, fly_velocity, traj_path
from .params import DT

RAW_DT = 0.05
SPIKE = dict(amp_thr=400.0, jump_thr=300.0, max_run=2)
_CACHE = {}
_VARIANT = re.compile(r"^(?P<ds>ds)?(?:_?clip(?P<clip>\d+(?:\.\d+)?))?$")


def fly_index(fly):
    """返回果蝇在 FLIES 中的序号。"""
    if fly in FLIES:
        return FLIES.index(fly)
    raise KeyError(f"未知果蝇 {fly!r}")


def raw_velocity_deg(fly):
    """原始 50 ms 记录，°/s（与 inputs.fly_velocity 的单位换算相同，未插值、未取整、未限幅）。"""
    if fly in FLY_FILES:
        return np.load(traj_path(fly)) * 180 / np.pi
    raise KeyError(fly)


def detect_spikes(v, amp_thr=SPIKE["amp_thr"], jump_thr=SPIKE["jump_thr"], max_run=SPIKE["max_run"]):
    """返回 (mask, dict(A=mask_A, B=mask_B))。"""
    v = np.asarray(v, dtype=float)
    a = np.abs(v)
    n = len(v)
    mA = np.zeros(n, dtype=bool)
    hi = a > amp_thr
    k = 0
    while k < n:
        if not hi[k]:
            k += 1
            continue
        j = k
        while j < n and hi[j]:
            j += 1
        if (j - k) <= max_run and k > 0 and j < n:
            ok = bool(np.all(a[k:j] - a[k - 1] > jump_thr) and np.all(a[k:j] - a[j] > jump_thr))
            if ok:
                mA[k:j] = True
        k = j
    mB = np.zeros(n, dtype=bool)
    if n >= 3:
        d1 = v[1:-1] - v[:-2]
        d2 = v[2:] - v[1:-1]
        mB[1:-1] = (np.abs(d1) > jump_thr) & (np.abs(d2) > jump_thr) & (d1 * d2 < 0)
    return mA | mB, dict(A=mA, B=mB)


def replace_linear(v, mask):
    """命中的采样用最近未命中采样之间的线性插值替换（两端外推为最近值）。"""
    v = np.asarray(v, dtype=float).copy()
    if not mask.any():
        return v
    idx = np.arange(len(v))
    good = ~mask
    v[mask] = np.interp(idx[mask], idx[good], v[good])
    return v


def process_velocity(raw_deg, dt=DT, clip=600.0):
    """与 inputs.fly_velocity 完全相同的插值、取整与限幅（clip 可变）。"""
    old_t = np.arange(len(raw_deg)) * RAW_DT
    new_t = np.arange(0, (len(raw_deg) - 1) * RAW_DT, dt)
    v = interp1d(old_t, raw_deg, kind="linear")(new_t)
    return np.clip(np.round(v, 2), -clip, clip)


def parse_variant(variant):
    if variant in (None, "", "orig"):
        return dict(despike=False, clip=600.0)
    m = _VARIANT.fullmatch(variant)
    if not m or (m.group("ds") is None and m.group("clip") is None):
        raise ValueError(f"无法解析轨迹变体 {variant!r}（可选 orig | ds | ds_clip450 | clip300 …）")
    return dict(despike=m.group("ds") is not None, clip=float(m.group("clip") or 600.0))


def velocity_variant(fly, variant="orig", dt=DT):
    """返回处理后的角速度（°/s，每 dt）。variant="orig" 时就是 inputs.fly_velocity(fly)。"""
    if variant in (None, "", "orig") and fly in FLY_FILES:
        return fly_velocity(fly, dt)
    key = (fly, variant or "orig", dt)
    if key not in _CACHE:
        spec = parse_variant(variant)
        raw = raw_velocity_deg(fly)
        if spec["despike"]:
            mask, _ = detect_spikes(raw)
            raw = replace_linear(raw, mask)
        _CACHE[key] = process_velocity(raw, dt, spec["clip"])
    return _CACHE[key]


def variant_report(fly, variant):
    """变体相对原始处理的改动：替换采样数、改变的积分步比例、最大绝对改变、总转角改变。"""
    spec = parse_variant(variant)
    raw = raw_velocity_deg(fly)
    mask, parts = detect_spikes(raw) if spec["despike"] else (np.zeros(len(raw), bool), dict(A=None, B=None))
    v0 = velocity_variant(fly, "orig")
    v1 = velocity_variant(fly, variant)
    d = v1 - v0
    return dict(fly=fly, variant=variant, n_raw=len(raw), n_replaced=int(mask.sum()),
                frac_replaced=float(mask.mean()),
                n_ruleA=int(parts["A"].sum()) if parts["A"] is not None else 0,
                n_ruleB=int(parts["B"].sum()) if parts["B"] is not None else 0,
                frac_steps_changed=float(np.mean(d != 0)), max_abs_change=float(np.max(np.abs(d))),
                identical_to_orig=bool(np.array_equal(v0, v1)),
                net_turn_change_deg=float(d.sum() * DT),
                clip=spec["clip"], frac_raw_above_clip=float(np.mean(np.abs(raw) > spec["clip"])))


def heading_occupancy(v_deg, dt, dpsi=1.0, start_deg=180.0):
    """按积分得到的朝向在 Δψ 箱中的占据比例（箱中心 kΔψ）。"""
    h = (start_deg + np.cumsum(np.asarray(v_deg, float)) * dt) % 360.0
    K = int(round(360.0 / dpsi))
    k = np.floor(h / dpsi + 0.5).astype(np.int64) % K
    p = np.bincount(k, minlength=K).astype(float)
    return p / p.sum()


def input_stats(v_raw_deg, raw_dt=RAW_DT, still_thr=10.0, dpsi=1.0):
    """单只果蝇的行为输入统计（50 ms 原始采样，先按论文流程限幅 ±600）：
    静止占比 |v| < still_thr、1° 朝向占据的不均匀度（1 − 归一化熵；相对均匀分布的 KL，nat）。"""
    v = np.clip(np.asarray(v_raw_deg, float), -600, 600)
    p = heading_occupancy(v, raw_dt, dpsi)
    nz = p[p > 0]
    H = float(-(nz * np.log(nz)).sum())
    K = len(p)
    return dict(stationary_frac=float(np.mean(np.abs(v) < still_thr)),
                occ_nonuniformity=float(1 - H / np.log(K)), occ_kl_uniform=float(np.log(K) - H),
                mean_abs_speed=float(np.mean(np.abs(v))), duration_s=float(len(v) * raw_dt))


def current_fly_table():
    """8 只果蝇：输入统计 + 尖峰计数（只读原始文件，不跑模拟）。"""
    rows = []
    for fly in FLIES:
        raw = raw_velocity_deg(fly)
        m, _ = detect_spikes(raw)
        rows.append(dict(fly=fly, file=FLY_FILES[fly], **input_stats(raw), n_spikes=int(m.sum()),
                         max_abs_raw=float(np.max(np.abs(raw))),
                         frac_above_300=float(np.mean(np.abs(raw) > 300)),
                         frac_above_450=float(np.mean(np.abs(raw) > 450)),
                         frac_above_600=float(np.mean(np.abs(raw) > 600))))
    return rows

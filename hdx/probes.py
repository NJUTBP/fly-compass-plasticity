"""评估：冻结权重探针、由权重直接计算的地图指标、黑暗路径积分试验。"""
import numpy as np

from .params import BIN, DT, theta
from .sim import cue_path, run
from .weights import W_vis_original, pen_weights


def wrap_deg(x):
    return (np.asarray(x, dtype=float) + 180.0) % 360.0 - 180.0


def circ_mean_deg(x):
    return float(np.degrees(np.angle(np.mean(np.exp(1j * np.deg2rad(x))))))


def frozen_probe(W, *, Wpen="npy", motor="original", prm=None, n_dirs=16, settle_s=2.0, cue="single"):
    """冻结 W（单通道、增益 1），对 n_dirs 个静止线索方向分别重置状态并呈现 settle_s 秒，
    取后一半时间 bump 相位的圆平均。返回 (线索角, 响应角, 幅值)，单位度。"""
    Wp = pen_weights(Wpen) if isinstance(Wpen, str) else Wpen
    T = int(round(settle_s / DT))
    v = np.zeros(T)
    cues = np.arange(n_dirs) * 360.0 / n_dirs
    resp = np.zeros(n_dirs)
    amps = np.zeros(n_dirs)
    for k, c in enumerate(cues):
        r = run(v, 0.0, WB0=W, muB=np.array([np.deg2rad(c)]), cueB=cue, gainB=1.0, plasticB=False,
                Wpen=Wp, motor=motor, prm=prm)
        half = len(r["phase"]) // 2
        resp[k] = np.degrees(np.angle(np.mean(np.exp(1j * r["phase"][half:])))) % 360
        amps[k] = float(np.mean(r["amp"][half:]))
    return cues, resp, amps


def probe_metrics(cues, resp, target_offset_deg=None):
    """d = 响应 − 线索。rmse_free：去掉整体偏移后的 RMSE（从零学习时用）；
    rmse_target：相对目标映射（响应 = 线索 − target_offset）的 RMSE。"""
    d = wrap_deg(np.asarray(resp) - np.asarray(cues))
    z = np.mean(np.exp(1j * np.deg2rad(d)))
    off = float(np.degrees(np.angle(z)))
    out = {"probe_offset_deg": off, "probe_consistency": float(abs(z)),
           "rmse_free": float(np.sqrt(np.mean(wrap_deg(d - off) ** 2)))}
    if target_offset_deg is not None:
        e = wrap_deg(d + target_offset_deg)
        out["rmse_target"] = float(np.sqrt(np.mean(e ** 2)))
        out["mean_shift_vs_target"] = circ_mean_deg(e)
    return out


def map_from_weights(W, Wmax=0.8, coverage_threshold=0.4):
    """直接由 R→EPG 权重计算的地图指标（不需要模拟）。
    对每个 R（列），用去抑制强度 Wmax−W 对 EPG 方向做圆平均，得到它“指向”的 EPG 方向 φ_j。
    map_consistency = |mean_j exp(i(φ_j − x_j))|（1 = 刚性一致的地图，0 = 无结构）；
    map_offset_deg 为整体偏移；map_resid_sd_deg 为去掉整体偏移后的残差；
    coverage 为原代码定义（至少被一个 R 强去抑制的 EPG 比例）；map_uniformity 为 φ 在环上分布的归一化熵。"""
    n = W.shape[0]
    th = theta(n)
    d = np.clip(Wmax - W, 0.0, None)
    z = (np.exp(1j * th)[:, None] * d).sum(axis=0)
    tot = d.sum(axis=0)
    sharp = np.abs(z) / np.maximum(tot, 1e-12)
    phi = np.angle(z)
    rel = np.where(sharp > 1e-6, np.exp(1j * (phi - th)), 0.0)
    zz = rel.mean()
    off = float(np.degrees(np.angle(zz)))
    resid = wrap_deg(np.degrees(phi - th) - off)
    hist = np.histogram(np.degrees(phi) % 360, bins=16, range=(0, 360))[0]
    p = hist[hist > 0] / max(hist.sum(), 1)
    unif = float(-(p * np.log(p)).sum() / np.log(16)) if len(p) else 0.0
    return {"map_consistency": float(abs(zz)), "map_offset_deg": off,
            "map_resid_sd_deg": float(np.sqrt(np.mean(resid ** 2))),
            "map_sharpness": float(sharp.mean()),
            "coverage": float(np.mean(W.min(axis=1) < coverage_threshold)),
            "map_uniformity": unif}


def pi_trial(v_true, *, Wpen, motor, prm, start_deg=180.0, settle_s=2.0, v_motor=None, W_vis=None):
    """线索可见 settle_s 秒建立 bump，随后黑暗，按 v_true 转动（PEN 接收 v_motor，默认 = v_true）。
    返回 (bump 累计位移, 真实累计转角)，单位度，每 10 ms 一个点，从黑暗开始计。"""
    Ts = int(round(settle_s / DT))
    v = np.concatenate([np.zeros(Ts), np.asarray(v_true, dtype=float)])
    vm = np.concatenate([np.zeros(Ts), np.asarray(v_true if v_motor is None else v_motor, dtype=float)])
    mu = cue_path(v, start=np.deg2rad(start_deg))
    nb = -(-len(v) // BIN)
    vis = np.zeros(nb)
    vis[:Ts // BIN] = 1.0
    W = W_vis_original() if W_vis is None else W_vis
    r = run(v, 0.0, WB0=W, muB=mu, visB=vis, plasticB=False, Wpen=Wpen, motor=motor, v_motor=vm, prm=prm)
    steps = r["rec_steps"]
    k0 = int(np.searchsorted(steps, Ts))
    ph = np.unwrap(r["phase"])
    bump = np.degrees(ph[k0:] - ph[k0])
    true = np.degrees(mu[steps[k0:] - 1] - mu[steps[k0] - 1])
    return bump, true, r["amp"][k0:]


def local_gain(bump, true, win=50, min_turn=5.0):
    """0.5 s 窗口内 Δbump 对 Δtrue 的过原点回归；只用 |Δtrue| > min_turn 的窗口。"""
    nb = len(bump) // win
    db = np.diff(bump[: nb * win + 1][::win])
    dt_ = np.diff(true[: nb * win + 1][::win])
    m = np.abs(dt_) > min_turn
    if m.sum() < 3:
        return float("nan")
    return float(np.sum(db[m] * dt_[m]) / np.sum(dt_[m] ** 2))

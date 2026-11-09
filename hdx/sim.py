"""对内核 run_net 的易用封装。"""
import numpy as np

from .kernel import run_net
from .params import BIN, CUE, DT, MOTOR, param_vector
from .weights import W_rec, pen_weights

_WREC = {}


def _wrec(n):
    if n not in _WREC:
        _WREC[n] = np.ascontiguousarray(W_rec(n), dtype=float)
    return _WREC[n]


def cue_path(v, start=np.pi, gain=1.0, dt=DT):
    """线索位置（弧度）：与原代码相同的逐步累加 mu ← mu + v_rad·dt·gain；第 t 个元素是第 t 步末尾的位置。"""
    v = np.asarray(v, dtype=float)
    d = v / 360 * 2 * np.pi * dt * gain
    return np.cumsum(np.concatenate(([float(start)], d)))[1:]


def _f1(x, default):
    return np.ascontiguousarray(np.atleast_1d(default if x is None else x), dtype=float)


def run(v_true, eta, *, WB0, muB=None, cueB="single", gainB=1.0, plasticB=True, visB=None,
        WA0=None, muA=None, cueA="single", gainA=0.0, plasticA=False, visA=None,
        Wpen="npy", motor="original", v_motor=None, local_gate=None, labels=None, n_labels=1,
        ref_mu=None, prm=None, rec_every=BIN, snap_every=0, E0=None, P0=None, record_E=False,
        tf_mode=0, tf_mu=None, tf_mu0=None, tf_kind=0, tf_par=None, tf_tab=None, force_tf_kernel=False):
    """运行一次网络。v_true 决定默认的线索运动；v_motor（默认 = v_true）驱动 PEN。
    返回 dict：WA, WB, E, P, phase(rad, 每 rec_every 步), amp, snaps, absacc(累计 |ΔW_B|，n×n),
    upd_R(每个 R 的累计 |ΔW_B|), upd_lab(按标签), upd_tot, updA_tot, rec_steps。
    第 k 个记录对应第 rec_steps[k] 步之后的状态，其视觉输入来自 mu[rec_steps[k]-1]。
    补充实验 A2（2026-10-23）：tf_mode=1 教师强制、2 相位强制，只替换可塑性的后突触目标，见 hdx/kernel_tf.py。
    tf_mode=0（默认）时调用未改动的 run_net，与此前逐位相同；force_tf_kernel 仅供一致性测试。"""
    v_true = np.ascontiguousarray(v_true, dtype=float)
    T = v_true.shape[0]
    n = WB0.shape[0]
    nbin = -(-T // BIN)
    if np.isscalar(eta):
        eta = np.full(T, float(eta))
    eta = np.ascontiguousarray(eta, dtype=float)
    if eta.shape[0] < T:
        raise ValueError("eta 比角速度序列短")
    eta = np.ascontiguousarray(eta[:T])
    muB = cue_path(v_true) if muB is None else _f1(muB, None)
    muA = _f1(muA, 0.0)
    WA0 = np.zeros((n, n)) if WA0 is None else WA0
    visA = _f1(visA, np.ones(nbin))
    visB = _f1(visB, np.ones(nbin))
    lg = np.ones((1, n)) if local_gate is None else np.ascontiguousarray(local_gate, dtype=float)
    lab = (np.zeros(1, dtype=np.int64) if labels is None
           else np.ascontiguousarray(labels, dtype=np.int64))
    ref = _f1(ref_mu, 0.0)
    Wp = pen_weights(Wpen, n) if isinstance(Wpen, str) else np.ascontiguousarray(Wpen, dtype=float)
    prm = param_vector() if prm is None else np.ascontiguousarray(prm, dtype=float)
    vm = v_true if v_motor is None else np.ascontiguousarray(v_motor, dtype=float)
    E0 = np.full(n, 0.1) if E0 is None else np.ascontiguousarray(E0, dtype=float)
    P0 = np.full(n, 0.1) if P0 is None else np.ascontiguousarray(P0, dtype=float)
    args = (vm, eta, muA, muB, visA, visB,
            np.ascontiguousarray(WA0, dtype=float), np.ascontiguousarray(WB0, dtype=float),
            _wrec(n), Wp, float(gainA), float(gainB), int(CUE[cueA]), int(CUE[cueB]),
            int(bool(plasticA)), int(bool(plasticB)), lg, lab, int(n_labels), ref, prm,
            int(MOTOR[motor]), int(rec_every), int(snap_every), int(BIN), E0, P0,
            int(bool(record_E)))
    if int(tf_mode) == 0 and not force_tf_kernel:
        out = run_net(*args)
    else:
        from .kernel_tf import run_net_tf
        if int(tf_mode) not in (0, 1, 2):
            raise ValueError(f"tf_mode 只能是 0/1/2，收到 {tf_mode!r}")
        if int(tf_mode) == 1 and tf_mu is None:
            raise ValueError("tf_mode=1 需要 tf_mu（模板中心，通常 = muB）")
        if int(tf_mode) != 0 and int(tf_kind) == 0 and (tf_par is None or len(tf_par) != 3):
            raise ValueError("tf_kind=0 需要 tf_par=[b0, a, kappa]")
        if int(tf_mode) != 0 and int(tf_kind) == 1 and (tf_tab is None or len(tf_tab) < 2):
            raise ValueError("tf_kind=1 需要 tf_tab（模板表格）")
        tmu = _f1(tf_mu, 0.0)
        tmu0 = float(tmu[0] if tf_mu0 is None else tf_mu0)
        tpar = _f1(tf_par, [0.0, 0.0, 0.0])
        ttab = _f1(tf_tab, [0.0, 0.0])
        out = run_net_tf(*args, int(tf_mode), tmu, tmu0, int(tf_kind), tpar, ttab)
    keys = ("WA", "WB", "E", "P", "phase", "amp", "snaps", "absacc", "upd_lab", "upd_tot", "updA_tot")
    res = dict(zip(keys, out))
    res["E_rec"] = out[-1]  # shape (n_record_times, 64) only for record_E=True
    res["upd_R"] = res["absacc"].sum(axis=0)
    res["rec_steps"] = np.arange(1, len(res["phase"]) + 1) * int(rec_every)
    return res


def bump_init(n=64, center_rad=np.pi, amp=0.8, kappa=8.0):
    """以 center 为中心的初始 EPG bump（权重无位置信息时用于打破对称）。"""
    th = np.arange(1, n + 1) * 2 * np.pi / n
    return 0.1 + amp * np.exp(kappa * (np.cos(th - center_rad) - 1.0))

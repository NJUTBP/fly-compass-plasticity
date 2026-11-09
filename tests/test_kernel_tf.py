"""A2 内核测试：教师强制（TF）/相位强制（PF）只改学习目标，关闭时与原内核逐位相同。

1  run_net_tf(tf_mode=0) 与未改动的 run_net 逐位相同（含学习、局部门控、参考电流、双通道、快照、record_E）
2  TF 的权重与“离线”Heun 积分逐位相同：离线积分完全不模拟网络，只用 η、突触前项与模板
3  TF 的权重与网络状态无关：改变 PEN 输入、初始 bump、PEN→EPG 权重，TF 权重不变，常规规则的权重会变
4  PF 用的确实是 bump 相位：冻结网络（τ 极大）时，PF 与以初始 bump 相位为常数中心的 TF 一致
5  表格模板与解析 von Mises 模板在插值误差内一致；关闭时 sim.run 的默认路径仍调用 run_net
运行：python tests/test_kernel_tf.py（无 numba 时为纯 Python，约 1–2 分钟；有 numba 时为编译时间）
"""
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

import numpy as np  # noqa: E402

from hdx import pi as PI  # noqa: E402
from hdx.kernel import run_net  # noqa: E402
from hdx.kernel_tf import run_net_tf  # noqa: E402
from hdx.params import BIN, P_NAMES, param_vector  # noqa: E402
from hdx.sim import _wrec, bump_init, cue_path, run  # noqa: E402
from hdx.weights import W_vis_original, pen_weights  # noqa: E402

KEYS = ("WA", "WB", "E", "P", "phase", "amp", "snaps", "absacc", "upd_lab", "upd_tot", "updA_tot", "E_rec")
CALIB = ROOT / "data" / "path_integration" / "calib_lin_x3_fast_uniform0.25.json"
TPL = np.array([0.08, 0.62, 7.5])          # 测试用 von Mises 模板（b0, a, κ），不是正式模板


def _velocity(T, seed=0):
    rng = np.random.default_rng(seed)
    x = np.cumsum(rng.standard_normal(T // BIN + 2)) * 25.0
    v = np.repeat(x, BIN)[:T]
    v[T // 3: T // 3 + 600] = 0.0                     # 一段停顿
    return np.ascontiguousarray(np.clip(v, -600, 600))


def _cfg():
    return PI.get("lin_x3_fast", str(CALIB) if CALIB.exists() else None)


def _args(T, *, motor_mode=2, plasticA=0, gainA=0.0, cue=0, use_lg=False, ref_amp=0.0, record_E=0,
          eta_const=None, seed=0, E0=None, Wpen=None, v_motor=None):
    v = _velocity(T, seed)
    cfg = _cfg()
    mu = cue_path(v)
    nb = -(-T // BIN)
    rng = np.random.default_rng(seed + 1)
    eta = (np.full(T, eta_const) if eta_const is not None
           else np.repeat(np.abs(rng.standard_normal(nb)) * 0.3, BIN)[:T])
    prm = cfg["prm"].copy()
    prm[P_NAMES.index("ref_amp")] = ref_amp
    lg = (np.ascontiguousarray(0.5 + rng.random((nb, 64))) if use_lg else np.ones((1, 64)))
    labels = rng.integers(0, 3, nb).astype(np.int64)
    WB0 = np.full((64, 64), 0.25)
    WA0 = W_vis_original() if plasticA or gainA else np.zeros((64, 64))
    vm = v if v_motor is None else v_motor
    if v_motor is None and cfg["calib"] is not None:
        vm = PI.motor_command(v, cfg["calib"])
    return (np.ascontiguousarray(vm, dtype=float), np.ascontiguousarray(eta, dtype=float),
            np.ascontiguousarray(mu + 0.3), np.ascontiguousarray(mu), np.ones(nb), np.ones(nb),
            np.ascontiguousarray(WA0, dtype=float), WB0, _wrec(64),
            np.ascontiguousarray(cfg["Wpen"] if Wpen is None else Wpen, dtype=float),
            float(gainA), 1.0, int(cue), int(cue), int(plasticA), 1, lg, labels, 3,
            np.ascontiguousarray(mu), prm, int(motor_mode), BIN, 1000, BIN,
            bump_init(center_rad=mu[0]) if E0 is None else E0, np.full(64, 0.1), int(record_E)), v, mu


def _same(a, b):
    bad = []
    for k, x, y in zip(KEYS, a, b):
        if not np.array_equal(np.asarray(x), np.asarray(y)):
            bad.append(k)
    return bad


def test_parity_tf_off():
    """run_net_tf(tf_mode=0) 与原 run_net 逐位相同（覆盖各个分支）。"""
    cases = {
        "calibrated_bumplin_lg_ref_recE": dict(motor_mode=2, use_lg=True, ref_amp=4.0, record_E=1),
        "original_motor_dual_plasticA": dict(motor_mode=0, plasticA=1, gainA=0.75, cue=1),
        "bump_motor_constant_eta": dict(motor_mode=1, eta_const=0.05),
    }
    for name, kw in cases.items():
        args, _, _ = _args(2500, **kw)
        a = run_net(*args)
        b = run_net_tf(*args, 0, np.zeros(1), 0.0, 0, np.zeros(3), np.zeros(2))
        bad = _same(a, b)
        assert not bad, f"{name}: 不一致的输出 {bad}"
    return "3 个分支组合逐位相同"


def tf_offline(eta, mu, vis, W0, prm, c_end, c0, tpl):
    """完全不模拟网络的 TF 权重积分：与内核相同的 Heun 公式、相同的突触前项时序。"""
    n = W0.shape[0]
    th = np.arange(1, n + 1) * 2 * np.pi / n
    dt, kappa, Wmax, s0vis, svis_at, svis_0 = (prm[P_NAMES.index(k)] for k in
                                                ("dt", "kappa", "W_vis_max", "s_hd_0_vis", "s_vis_at", "s_vis_0"))
    gB = np.zeros(n)
    W = W0.copy()
    for t in range(len(eta)):
        b = t // BIN
        a = eta[t]
        if a != 0.0:
            pre = 1 / (1 + np.exp(-svis_at * (gB - svis_0)))
            c1 = c0 if t == 0 else c_end[t - 1]
            B1 = tpl[0] + tpl[1] * np.exp(tpl[2] * (np.cos(th - c1) - 1.0))
            post1 = np.maximum(1 - B1 / s0vis, 0.0)
            q1 = pre[np.newaxis, :] * (Wmax * post1[:, np.newaxis] - W)
            W2 = W + a * dt * q1
            B2 = tpl[0] + tpl[1] * np.exp(tpl[2] * (np.cos(th - c_end[t]) - 1.0))
            post2 = np.maximum(1 - B2 / s0vis, 0.0)
            q2 = pre[np.newaxis, :] * (Wmax * post2[:, np.newaxis] - W2)
            W = W + (a * dt * q1 + a * dt * q2) / 2
        ib = min(b, len(vis) - 1)
        gB = vis[ib] * (np.exp(kappa * np.cos(th - mu[t])) / np.exp(kappa))
    return W


def test_tf_equals_offline_and_network_independent():
    T = 3000
    args, v, mu = _args(T, motor_mode=2)
    tf = (1, np.ascontiguousarray(mu), float(np.pi), 0, TPL, np.zeros(2))
    W_kernel = run_net_tf(*args, *tf)[1]
    W_off = tf_offline(args[1], mu, args[5], args[7], args[20], mu, np.pi, TPL)
    err = float(np.max(np.abs(W_kernel - W_off)))
    assert err == 0.0 or err < 1e-14, f"TF 内核与离线积分不一致：max|ΔW| = {err:.3e}"
    # 网络状态改变：PEN 输入置零（无路径积分）、初始 bump 平移 90°、PEN 权重换成原始矩阵
    lst = list(args)
    lst[0] = np.zeros(T)
    lst[25] = bump_init(center_rad=mu[0] + np.pi / 2)
    lst[9] = np.ascontiguousarray(pen_weights("npy") * 0.5)
    W_perturbed = run_net_tf(*lst, *tf)[1]
    assert np.array_equal(W_kernel, W_perturbed), "TF 权重依赖了网络状态"
    # 对照：常规目标下同样的扰动必须改变权重（否则上面的检验没有分辨力）
    W_reg = run_net(*args)[1]
    W_reg_p = run_net(*lst)[1]
    d_reg = float(np.max(np.abs(W_reg - W_reg_p)))
    assert d_reg > 1e-6, f"常规规则对网络扰动不敏感（{d_reg:.2e}），检验无分辨力"
    return f"TF 与离线积分 max|ΔW| = {err:.1e}；网络扰动下 TF 权重逐位不变，常规权重变化 {d_reg:.2e}"


def test_pf_uses_bump_phase():
    T = 2000
    args, v, mu = _args(T, motor_mode=2)
    lst = list(args)
    prm = lst[20].copy()
    prm[P_NAMES.index("tau_hd")] = 1e12
    prm[P_NAMES.index("tau_hr")] = 1e12
    lst[20] = prm
    E0 = bump_init(center_rad=1.234)
    lst[25] = E0
    th = np.arange(1, 65) * 2 * np.pi / 64
    c0 = float(np.arctan2(np.dot(np.sin(th), E0), np.dot(np.cos(th), E0)))
    W_pf = run_net_tf(*lst, 2, np.zeros(1), 0.0, 0, TPL, np.zeros(2))[1]
    W_tf = run_net_tf(*lst, 1, np.array([c0]), c0, 0, TPL, np.zeros(2))[1]
    err = float(np.max(np.abs(W_pf - W_tf)))
    assert err < 1e-12, f"PF 与“初始 bump 相位为中心”的 TF 不一致：{err:.3e}"
    W_tf_true = run_net_tf(*lst, 1, np.ascontiguousarray(mu), float(np.pi), 0, TPL, np.zeros(2))[1]
    d = float(np.max(np.abs(W_pf - W_tf_true)))
    assert d > 1e-6, "PF 与以真实朝向为中心的 TF 相同，检验无分辨力"
    return f"冻结网络下 PF = TF(中心 = bump 相位)，max|ΔW| = {err:.1e}；与真实朝向 TF 相差 {d:.2e}"


def test_table_template_and_default_dispatch():
    T = 1500
    args, v, mu = _args(T, motor_mode=2)
    L = 7200
    d = -np.pi + 2 * np.pi * np.arange(L) / L
    tab = TPL[0] + TPL[1] * np.exp(TPL[2] * (np.cos(d) - 1.0))
    W_vm = run_net_tf(*args, 1, np.ascontiguousarray(mu), float(np.pi), 0, TPL, np.zeros(2))[1]
    W_tab = run_net_tf(*args, 1, np.ascontiguousarray(mu), float(np.pi), 1, np.zeros(3), tab)[1]
    err = float(np.max(np.abs(W_vm - W_tab)))
    assert err < 1e-6, f"表格模板与解析模板差 {err:.2e}"
    # sim.run 默认路径：与直接调用 run_net 相同
    cfg = _cfg()
    r0 = run(v, args[1], WB0=np.full((64, 64), 0.25), muB=mu, Wpen=cfg["Wpen"], motor=cfg["motor"], prm=cfg["prm"],
             v_motor=args[0], E0=bump_init(center_rad=mu[0]), snap_every=1000)
    r1 = run(v, args[1], WB0=np.full((64, 64), 0.25), muB=mu, Wpen=cfg["Wpen"], motor=cfg["motor"], prm=cfg["prm"],
             v_motor=args[0], E0=bump_init(center_rad=mu[0]), snap_every=1000, force_tf_kernel=True)
    bad = [k for k in KEYS if not np.array_equal(np.asarray(r0[k]), np.asarray(r1[k]))]
    assert not bad, f"sim.run 默认路径与 TF 内核(关)不一致：{bad}"
    return f"表格模板误差 {err:.1e}；sim.run 默认与 force_tf_kernel 逐位相同"


if __name__ == "__main__":
    from hdx.jit import HAVE_NUMBA
    print(f"numba: {HAVE_NUMBA}")
    ok = True
    for name, fn in list(globals().items()):
        if name.startswith("test_") and callable(fn):
            try:
                print(f"PASS {name}: {fn()}")
            except AssertionError as e:
                ok = False
                print(f"FAIL {name}: {e}")
    sys.exit(0 if ok else 1)

"""Heun 积分内核：EPG + PEN + 两个视觉通道（A、B）+ 可选外部参考电流。

与原 hdmodel.model.simulate 的关系：motor_mode=0、只用通道 B、无参考电流、无局部门控时，每一步的
运算与顺序与原代码相同——视觉活动 g 在每步末尾按新线索位置计算（第一步 g=0）；Heun 第二阶段沿用本步
开头的视觉电流；第 t 步 PEN 用 v[t-1]；R→EPG 更新 dW = (η·dt)·σ[s_vis_at(g−s_vis_0)]·(W_max·[1−EPG/0.85]₊ − W)。
一致性检查见 experiments/p0_0_parity.py。
"""
import numpy as np

from .jit import jit


@jit
def run_net(v_motor, eta, muA, muB, visA, visB, WA0, WB0, Wrec, Wpen,
            gainA, gainB, cue_modeA, cue_modeB, plasticA, plasticB,
            local_gate, label, n_labels, ref_mu, prm, motor_mode,
            rec_every, snap_every, bin_steps, E0, P0, record_E):
    """参数（数组均为 float64，除 label 为 int64）：
    v_motor (T,)        驱动 PEN 的角速度 (deg/s)
    eta (T,)            每步 R→EPG 学习率（全局门控已乘入）
    muA, muB            (T,) 第 t 步末尾的线索位置 (rad)；长度 1 表示固定不动
    visA, visB (nbin,)  每 10 ms 的可见度（0 = 黑暗）
    WA0, WB0 (n,n)      两个通道的初始 R→EPG 权重（行 EPG，列 R）
    gainA, gainB        视觉电流系数（0 = 该通道不存在）；原代码单通道即 1/visual_divisor
    cue_modeA/B         0 单线索，1 等强双线索（原代码的 cos(2x−2μ) 写法）
    plasticA/B          0/1
    local_gate          (nbin,n) 通道 B 每个 R 的局部门控（乘在突触前项上）；(1,n) 表示不用
    label (nbin,)       更新量归类标签；n_labels 为类别数
    ref_mu              外部参考电流中心 (rad)，prm 中 ref_amp=0 时不用
    prm                 见 params.P_NAMES
    motor_mode          0 original, 1 bump, 2 bumplin
    E0, P0 (n,)         初始 EPG / PEN 活动
    """
    n = WB0.shape[0]
    T = v_motor.shape[0]
    dt = prm[0]
    tau_hd = prm[1]
    tau_hr = prm[2]
    I_n = prm[3]
    I_hr = prm[4]
    W_hdhr = prm[5]
    s_max = prm[6]
    sat = prm[7]
    v0 = prm[8]
    kappa = prm[9]
    Wmax = prm[10]
    s0vis = prm[11]
    svis_at = prm[12]
    svis_0 = prm[13]
    k_lin = prm[14]
    ref_amp = prm[15]
    ref_kappa = prm[16]

    th = np.arange(1, n + 1) * 2 * np.pi / n
    cth = np.cos(th)
    sth = np.sin(th)
    E = E0.copy()
    P = P0.copy()
    WA = WA0.copy()
    WB = WB0.copy()
    gA = np.zeros(n)
    gB = np.zeros(n)
    u = np.zeros(n)
    v = 0.0
    useA = gainA != 0.0
    useB = gainB != 0.0
    use_ref = ref_amp != 0.0
    use_lg = local_gate.shape[0] > 1
    nA = muA.shape[0]
    nB = muB.shape[0]
    nref = ref_mu.shape[0]
    nvA = visA.shape[0]
    nvB = visB.shape[0]
    nlg = local_gate.shape[0]
    nlab = label.shape[0]
    u0 = s_max / (1.0 + np.exp(-sat * (0.0 - v0)))

    nrec = 0
    if T > 0:
        nrec = (T - 1) // rec_every
    phase = np.zeros(nrec)
    amp = np.zeros(nrec)
    # Recording only: does not feed back into the dynamical equations.
    E_rec = np.zeros((nrec if record_E else 0, n))
    nsnap = 1
    if snap_every > 0 and T > 0:
        nsnap = (T - 1) // snap_every + 1
    snaps = np.zeros((nsnap, n, n))
    snaps[0] = WB0
    absacc = np.zeros((n, n))
    upd_lab = np.zeros(n_labels)
    upd_tot = 0.0
    updA_tot = 0.0
    ir = 0
    isn = 1

    preA = np.zeros(n)
    preB = np.zeros(n)
    qA1 = np.zeros((n, n))
    qA2 = np.zeros((n, n))
    WA2 = np.zeros((n, n))
    qB1 = np.zeros((n, n))
    qB2 = np.zeros((n, n))
    WB2 = np.zeros((n, n))

    for t in range(T):
        b = t // bin_steps
        a = eta[t]
        learnA = (plasticA != 0) and (a != 0.0)
        learnB = (plasticB != 0) and (a != 0.0)

        # ---- 本步内不变的输入 ----
        vis = np.zeros(n)
        if useA:
            vis = vis - gainA * (WA @ gA)
        if useB:
            vis = vis - gainB * (WB @ gB)
        if use_ref:
            if nref > 1:
                m = ref_mu[t]
            else:
                m = ref_mu[0]
            vis = vis + ref_amp * np.exp(ref_kappa * (np.cos(th - m) - 1.0))

        ue = s_max / (1.0 + np.exp(-sat * (-v - v0)))
        uo = s_max / (1.0 + np.exp(-sat * (v - v0)))
        if motor_mode == 0:
            u[0::2] = ue
            u[1::2] = uo
        else:
            if motor_mode == 1:
                de = ue - u0
                dodd = uo - u0
            else:
                de = k_lin * max(-v, 0.0)
                dodd = k_lin * max(v, 0.0)
            me = np.mean(E[0::2])
            mo = np.mean(E[1::2])
            if me < 1e-12:
                me = 1e-12
            if mo < 1e-12:
                mo = 1e-12
            u[0::2] = u0 + de * E[0::2] / me
            u[1::2] = u0 + dodd * E[1::2] / mo

        if learnA:
            preA = 1 / (1 + np.exp(-svis_at * (gA - svis_0)))
        if learnB:
            preB = 1 / (1 + np.exp(-svis_at * (gB - svis_0)))
            if use_lg:
                lb = b
                if lb > nlg - 1:
                    lb = nlg - 1
                preB = preB * local_gate[lb]

        # ---- Heun 第一阶段 ----
        ih = Wrec @ E + vis + Wpen @ P + I_n
        ih = np.maximum(ih, 0.0)
        ip = W_hdhr * E + u + I_hr
        ip = np.maximum(ip, 0.0)
        dE1 = dt / tau_hd * (-E + (1 - E) * ih)
        dP1 = dt / tau_hr * (-P + (1 - P) * ip)
        post1 = np.maximum(1 - E / s0vis, 0.0)
        if learnB:
            qB1 = preB[np.newaxis, :] * (Wmax * post1[:, np.newaxis] - WB)
            WB2 = WB + a * dt * qB1
        if learnA:
            qA1 = preA[np.newaxis, :] * (Wmax * post1[:, np.newaxis] - WA)
            WA2 = WA + a * dt * qA1

        # ---- Heun 第二阶段（视觉电流沿用本步开头的值）----
        E2 = E + dE1
        P2 = P + dP1
        ih2 = Wrec @ E2 + vis + Wpen @ P2 + I_n
        ih2 = np.maximum(ih2, 0.0)
        ip2 = W_hdhr * E2 + u + I_hr
        ip2 = np.maximum(ip2, 0.0)
        dE2 = dt / tau_hd * (-E2 + (1 - E2) * ih2)
        dP2 = dt / tau_hr * (-P2 + (1 - P2) * ip2)
        post2 = np.maximum(1 - E2 / s0vis, 0.0)
        E = E + 0.5 * (dE1 + dE2)
        P = P + 0.5 * (dP1 + dP2)
        if learnB:
            qB2 = preB[np.newaxis, :] * (Wmax * post2[:, np.newaxis] - WB2)
            dWB = (a * dt * qB1 + a * dt * qB2) / 2
            WB = WB + dWB
            absd = np.abs(dWB)
            absacc += absd
            s = absd.sum()
            upd_tot += s
            lb2 = b
            if lb2 > nlab - 1:
                lb2 = nlab - 1
            upd_lab[label[lb2]] += s
        if learnA:
            qA2 = preA[np.newaxis, :] * (Wmax * post2[:, np.newaxis] - WA2)
            dWA = (a * dt * qA1 + a * dt * qA2) / 2
            WA = WA + dWA
            updA_tot += np.abs(dWA).sum()

        # ---- 记录（与原代码相同：t>0 且每 rec_every 步一次）----
        if t > 0 and t % rec_every == 0 and ir < nrec:
            x = np.dot(cth, E)
            y = np.dot(sth, E)
            ssum = E.sum()
            if ssum < 1e-20:
                ssum = 1e-20
            phase[ir] = np.arctan2(y, x)
            amp[ir] = np.sqrt(x * x + y * y) / ssum
            if record_E:
                E_rec[ir, :] = E
            ir += 1
        if snap_every > 0 and t > 0 and t % snap_every == 0 and isn < nsnap:
            snaps[isn] = WB
            isn += 1

        # ---- 读入下一步的角速度，按新线索位置计算视觉活动 ----
        v = v_motor[t]
        if useA:
            if nA > 1:
                mA = muA[t]
            else:
                mA = muA[0]
            ia = b
            if ia > nvA - 1:
                ia = nvA - 1
            if cue_modeA == 0:
                gA = visA[ia] * (np.exp(kappa * np.cos(th - mA)) / np.exp(kappa))
            else:
                gA = visA[ia] * (np.exp(kappa * np.cos(2 * th - 2 * mA)) / np.exp(kappa))
        if useB:
            if nB > 1:
                mB = muB[t]
            else:
                mB = muB[0]
            ib = b
            if ib > nvB - 1:
                ib = nvB - 1
            if cue_modeB == 0:
                gB = visB[ib] * (np.exp(kappa * np.cos(th - mB)) / np.exp(kappa))
            else:
                gB = visB[ib] * (np.exp(kappa * np.cos(2 * th - 2 * mB)) / np.exp(kappa))

    return WA, WB, E, P, phase, amp, snaps, absacc, upd_lab, upd_tot, updA_tot, E_rec


@jit
def record_window_states(v_motor, eta, muB, visB, WB0, Wrec, Wpen,
                         gainB, cue_modeB, plasticB, prm, motor_mode,
                         rec_every, bin_steps, E0, P0, sample_j, sample_is):
    """Recording-only companion kernel for the initial illustration window (Supplementary Fig. 2D-E).

    Integrates the exact same Heun equations as run_net (single channel B, no local gate, no external reference)
    and records E_i(t), P_i(t) (lP-EN = odd 1-based / 0::2, rP-EN = even 1-based / 1::2), RU visual activity g_j(t),
    and selected synaptic trajectories W_{i, sample_j}(t) at every rec_every steps (t > 0).
    """
    n = WB0.shape[0]
    T = v_motor.shape[0]
    dt = prm[0]
    tau_hd = prm[1]
    tau_hr = prm[2]
    I_n = prm[3]
    I_hr = prm[4]
    W_hdhr = prm[5]
    s_max = prm[6]
    sat = prm[7]
    v0 = prm[8]
    kappa = prm[9]
    Wmax = prm[10]
    s0vis = prm[11]
    svis_at = prm[12]
    svis_0 = prm[13]
    k_lin = prm[14]

    th = np.arange(1, n + 1) * 2 * np.pi / n
    E = E0.copy()
    P = P0.copy()
    WB = WB0.copy()
    gB = np.zeros(n)
    u = np.zeros(n)
    v = 0.0
    useB = gainB != 0.0
    nB = muB.shape[0]
    nvB = visB.shape[0]
    u0 = s_max / (1.0 + np.exp(-sat * (0.0 - v0)))

    nrec = 0
    if T > 0:
        nrec = (T - 1) // rec_every
    nsamp = sample_is.shape[0]
    E_rec = np.zeros((nrec, n))
    P_rec = np.zeros((nrec, n))
    g_rec = np.zeros((nrec, n))
    W_rec = np.zeros((nrec, nsamp))

    preB = np.zeros(n)
    qB1 = np.zeros((n, n))
    qB2 = np.zeros((n, n))
    WB2 = np.zeros((n, n))
    ir = 0

    for t in range(T):
        b = t // bin_steps
        a = eta[t]
        learnB = (plasticB != 0) and (a != 0.0)

        vis = np.zeros(n)
        if useB:
            vis = vis - gainB * (WB @ gB)

        ue = s_max / (1.0 + np.exp(-sat * (-v - v0)))
        uo = s_max / (1.0 + np.exp(-sat * (v - v0)))
        if motor_mode == 0:
            u[0::2] = ue
            u[1::2] = uo
        else:
            if motor_mode == 1:
                de = ue - u0
                dodd = uo - u0
            else:
                de = k_lin * max(-v, 0.0)
                dodd = k_lin * max(v, 0.0)
            me = np.mean(E[0::2])
            mo = np.mean(E[1::2])
            if me < 1e-12:
                me = 1e-12
            if mo < 1e-12:
                mo = 1e-12
            u[0::2] = u0 + de * E[0::2] / me
            u[1::2] = u0 + dodd * E[1::2] / mo

        if learnB:
            preB = 1 / (1 + np.exp(-svis_at * (gB - svis_0)))

        ih = Wrec @ E + vis + Wpen @ P + I_n
        ih = np.maximum(ih, 0.0)
        ip = W_hdhr * E + u + I_hr
        ip = np.maximum(ip, 0.0)
        dE1 = dt / tau_hd * (-E + (1 - E) * ih)
        dP1 = dt / tau_hr * (-P + (1 - P) * ip)
        post1 = np.maximum(1 - E / s0vis, 0.0)
        if learnB:
            qB1 = preB[np.newaxis, :] * (Wmax * post1[:, np.newaxis] - WB)
            WB2 = WB + a * dt * qB1

        E2 = E + dE1
        P2 = P + dP1
        ih2 = Wrec @ E2 + vis + Wpen @ P2 + I_n
        ih2 = np.maximum(ih2, 0.0)
        ip2 = W_hdhr * E2 + u + I_hr
        ip2 = np.maximum(ip2, 0.0)
        dE2 = dt / tau_hd * (-E2 + (1 - E2) * ih2)
        dP2 = dt / tau_hr * (-P2 + (1 - P2) * ip2)
        post2 = np.maximum(1 - E2 / s0vis, 0.0)
        E = E + 0.5 * (dE1 + dE2)
        P = P + 0.5 * (dP1 + dP2)
        if learnB:
            qB2 = preB[np.newaxis, :] * (Wmax * post2[:, np.newaxis] - WB2)
            WB = WB + 0.5 * a * dt * (qB1 + qB2)

        if t > 0 and t % rec_every == 0 and ir < nrec:
            E_rec[ir, :] = E
            P_rec[ir, :] = P
            g_rec[ir, :] = gB
            for k in range(nsamp):
                W_rec[ir, k] = WB[sample_is[k], sample_j]
            ir += 1

        v = v_motor[t]
        if useB:
            if nB > 1:
                mB = muB[t]
            else:
                mB = muB[0]
            ib = b
            if ib > nvB - 1:
                ib = nvB - 1
            if cue_modeB == 0:
                gB = visB[ib] * (np.exp(kappa * np.cos(th - mB)) / np.exp(kappa))
            else:
                gB = visB[ib] * (np.exp(kappa * np.cos(2 * th - 2 * mB)) / np.exp(kappa))

    return E_rec, P_rec, g_rec, W_rec

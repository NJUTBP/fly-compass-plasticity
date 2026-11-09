"""Heun 积分内核的“学习目标替换”版本（补充实验 A2；2026-10-23 新增）。

run_net_tf 与 hdx/kernel.py 的 run_net 逐行相同，只在 R→EPG 更新的后突触目标处多一个分支：
    tf_mode = 0  目标 T_i = W_max·[1 − E_i/E0]₊（与 run_net 完全相同，用于一致性检验）
    tf_mode = 1  教师强制（TF）：T_i = W_max·[1 − B(θ_i − c)/E0]₊，模板中心 c = 外部给定的朝向 tf_mu
    tf_mode = 2  相位强制（PF）：同上，但 c = 当下 EPG 群体向量的相位（bump 相位），只去掉幅度与形状的差异
网络动力学（EPG、PEN、视觉电流、参考电流）不做任何改动；模板只进入可塑性更新，不进入任何电流。

Heun 两个阶段的目标与原内核一一对应：
    阶段 1（本步开始时刻）：原内核用 E；TF 用 c1 = tf_mu[t−1]（t=0 时 tf_mu0）；PF 用 phase(E)
    阶段 2（本步末尾的预测）：原内核用 E2 = E + dE1；TF 用 c2 = tf_mu[t]；PF 用 phase(E2)
tf_mu 与 muB 的约定相同：tf_mu[t] 是第 t 步末尾的位置；第 t 步的突触前项来自 muB[t−1]，与 c1 同一时刻。
模板 B：tf_kind = 0 为 von Mises，tf_par = [基线 b0, 幅度 a, 集中度 κ]，B(Δ) = b0 + a·exp(κ(cos Δ − 1))；
        tf_kind = 1 为表格，tf_tab[l] 是 Δ = −π + 2πl/L 处的值，周期线性插值。
不改 hdx/kernel.py，因此所有已有实验（tf_mode 不出现时 sim.run 仍调用 run_net）逐位不变。
"""
import numpy as np

from .jit import jit


@jit
def run_net_tf(v_motor, eta, muA, muB, visA, visB, WA0, WB0, Wrec, Wpen,
               gainA, gainB, cue_modeA, cue_modeB, plasticA, plasticB,
               local_gate, label, n_labels, ref_mu, prm, motor_mode,
               rec_every, snap_every, bin_steps, E0, P0, record_E,
               tf_mode, tf_mu, tf_mu0, tf_kind, tf_par, tf_tab):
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
    ntf = tf_mu.shape[0]
    Ltab = tf_tab.shape[0]
    twopi = 2 * np.pi

    nrec = 0
    if T > 0:
        nrec = (T - 1) // rec_every
    phase = np.zeros(nrec)
    amp = np.zeros(nrec)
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
    B1 = np.zeros(n)
    B2 = np.zeros(n)
    c1 = 0.0
    c2 = 0.0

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
        if tf_mode == 0:
            post1 = np.maximum(1 - E / s0vis, 0.0)
        else:
            post1 = np.zeros(n)
            if learnA or learnB:
                if tf_mode == 1:
                    if ntf > 1:
                        if t > 0:
                            c1 = tf_mu[t - 1]
                        else:
                            c1 = tf_mu0
                    else:
                        c1 = tf_mu[0]
                else:
                    c1 = np.arctan2(np.dot(sth, E), np.dot(cth, E))
                if tf_kind == 0:
                    B1 = tf_par[0] + tf_par[1] * np.exp(tf_par[2] * (np.cos(th - c1) - 1.0))
                else:
                    for i in range(n):
                        d = (th[i] - c1 + np.pi) % twopi
                        x = d / twopi * Ltab
                        i0 = int(np.floor(x))
                        f = x - i0
                        i0 = i0 % Ltab
                        i1 = (i0 + 1) % Ltab
                        B1[i] = (1.0 - f) * tf_tab[i0] + f * tf_tab[i1]
                post1 = np.maximum(1 - B1 / s0vis, 0.0)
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
        if tf_mode == 0:
            post2 = np.maximum(1 - E2 / s0vis, 0.0)
        else:
            post2 = np.zeros(n)
            if learnA or learnB:
                if tf_mode == 1:
                    if ntf > 1:
                        c2 = tf_mu[t]
                    else:
                        c2 = tf_mu[0]
                else:
                    c2 = np.arctan2(np.dot(sth, E2), np.dot(cth, E2))
                if tf_kind == 0:
                    B2 = tf_par[0] + tf_par[1] * np.exp(tf_par[2] * (np.cos(th - c2) - 1.0))
                else:
                    for i in range(n):
                        d = (th[i] - c2 + np.pi) % twopi
                        x = d / twopi * Ltab
                        i0 = int(np.floor(x))
                        f = x - i0
                        i0 = i0 % Ltab
                        i1 = (i0 + 1) % Ltab
                        B2[i] = (1.0 - f) * tf_tab[i0] + f * tf_tab[i1]
                post2 = np.maximum(1 - B2 / s0vis, 0.0)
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

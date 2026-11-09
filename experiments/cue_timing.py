"""视觉线索有效性与转动时序的交互实验（含运动模糊场景；Supplementary Figs. 8–9）。

A/B 双视觉通道：A（原始地图，固定，增益 0.75）提供朝向参考；B（增益 0.25）可塑，线索在 heading+60°（正确）
或 heading−60°（误导）。每只果蝇取 --n-win 个不重叠窗口；先在果蝇内平均，再做 n=8 的配对比较。
场景：
  high_valid / low_valid  正确信息放在平均转速较高 / 较低的那一半 3 s 时段
  blur                    B 始终在 +60°，但位置噪声 SD = blur_k·|v|（信息自然与转动负相关）
  all_valid               无冲突基线
规则：none fixed DA DA_k10 DA_s15 DA_s30 DA_s45 speed oracle（DA_k10 = DA 动力学加快 10 倍；blur 下 oracle = 按噪声精度加权）；
--map-gate 另加 fixed_map DA_map fixed_map_s15（已学地图的预测门控，配合 --init acquired 使用）。
主要指标：B 单独、冻结后的 16 方向探针相对目标映射（响应 = 线索 − 60°）的 RMSE（rmse_target）。

  python experiments/cue_timing.py run --workers 12
  python experiments/cue_timing.py run --init acquired --map-gate --regimes high_valid low_valid --tag repair --workers 12
  python experiments/cue_timing.py run --ref pi --pi lin_x3_fast --calib data/path_integration/calib_lin_x3_fast_uniform0.25.json --init uniform --tag pi --workers 12
  python experiments/cue_timing.py analyze [--tag repair]
  python experiments/cue_timing.py run --quick
"""
import argparse

import _common
import numpy as np

from hdx import DATA_DIR, inputs
from hdx import pi as PI
from hdx.params import BIN, DT, theta
from hdx.probes import frozen_probe, probe_metrics, wrap_deg
from hdx.runner import collect, run_jobs
from hdx.signals import bin_means, build_rate, per_step, presyn_opportunity
from hdx.sim import bump_init, cue_path, run
from hdx.weights import W_vis_init, W_vis_original

REGIMES = ["high_valid", "low_valid", "blur", "all_valid"]
RULES = ["none", "fixed", "DA", "DA_k10", "DA_s15", "DA_s30", "DA_s45", "speed", "oracle"]
MAP_RULES = ["fixed_map", "DA_map", "fixed_map_s15"]
OFFSET = np.pi / 3          # +60°


def make_task(job, v, rng):
    """返回 muB、每步 valid、每 bin 标签、blur 的每步精度权重。"""
    T = len(v)
    head = cue_path(v)
    ep_len = int(round(3 / DT))
    n_ep = -(-T // ep_len)
    ep = np.minimum(np.arange(T) // ep_len, n_ep - 1)
    speed_ep = np.array([np.mean(np.abs(v[k * ep_len:(k + 1) * ep_len])) for k in range(n_ep)])
    regime = job["regime"]
    precision = np.ones(T)
    if regime in ("high_valid", "low_valid"):
        order = np.argsort(speed_ep, kind="stable")
        valid_ep = np.zeros(n_ep, dtype=bool)
        valid_ep[order[n_ep // 2:] if regime == "high_valid" else order[: n_ep // 2]] = True
    else:
        valid_ep = np.ones(n_ep, dtype=bool)
    offset = np.where(valid_ep[ep], OFFSET, -OFFSET).astype(float)
    fade = int(round(0.15 / DT))
    for k in range(1, n_ep):
        if valid_ep[k] != valid_ep[k - 1]:
            a, b = (OFFSET if valid_ep[k - 1] else -OFFSET), (OFFSET if valid_ep[k] else -OFFSET)
            s = k * ep_len
            m = min(fade, T - s)
            offset[s:s + m] = a + (np.arange(1, m + 1) / fade) * (b - a)
    if regime == "blur":
        nb = -(-T // BIN)
        dtb = DT * BIN
        rho = np.exp(-dtb / 0.1)
        x = np.zeros(nb)
        z = rng.standard_normal(nb)
        for i in range(1, nb):
            x[i] = rho * x[i - 1] + np.sqrt(1 - rho ** 2) * z[i]
        sp = bin_means(np.abs(v))
        lp = np.zeros(nb)
        for i in range(1, nb):
            lp[i] = rho * lp[i - 1] + (1 - rho) * sp[i]
        sd_deg = job["blur_k"] * lp
        tb = (np.arange(nb) + 1) * BIN - 1
        noise = np.interp(np.arange(T), tb, np.deg2rad(sd_deg * x))
        offset = offset + noise
        precision = np.interp(np.arange(T), tb, 1.0 / (1.0 + (sd_deg / 10.0) ** 2))
        labels = _common.speed_labels(v, (30, 100))
    else:
        labels = (valid_ep[np.minimum((_common.bin_end_index(T)) // ep_len, n_ep - 1)]).astype(np.int64)
    return head, np.ascontiguousarray(head + offset), valid_ep[ep], labels, precision


def map_gate(WA, WB0, headA_bins, muB_bins):
    """已学地图的预测一致性：A、B 各自权重预测的 bump 方向之差 δ → C = 0.05+0.95·exp(−δ²/2·35²)，滞后 1 个 bin。"""
    th = theta()
    gA = np.exp(15 * np.cos(th[None, :] - headA_bins[:, None])) / np.exp(15)
    gB = np.exp(15 * np.cos(th[None, :] - muB_bins[:, None])) / np.exp(15)
    zA = (-(gA @ WA.T)) @ np.exp(1j * th)
    zB = (-(gB @ WB0.T)) @ np.exp(1j * th)
    delta = np.degrees(np.abs(np.angle(zB * np.conj(zA))))
    C = 0.05 + 0.95 * np.exp(-delta ** 2 / (2 * 35.0 ** 2))
    return np.r_[1.0, C[:-1]]


def network(job, v, da, head, muB, labels, eta, cfg, WB0, plastic=True):
    T = len(v)
    nb = -(-T // BIN)
    if job["ref"] == "A":
        return run(v, eta, WB0=WB0, muB=muB, gainB=0.25, plasticB=plastic, WA0=W_vis_original(), muA=head,
                   gainA=0.75, labels=labels, n_labels=3, Wpen=cfg["Wpen"], motor=cfg["motor"], prm=cfg["prm"])
    visA = np.zeros(nb)
    visA[: int(2 / (DT * BIN))] = 1.0       # A 只在开头 2 s 出现，用来放置 bump；之后靠路径积分
    return run(v, eta, WB0=WB0, muB=muB, gainB=1.0, plasticB=plastic, WA0=W_vis_original(), muA=head,
               gainA=1.0, visA=visA, labels=labels, n_labels=3, Wpen=cfg["Wpen"], motor=cfg["motor"],
               prm=cfg["prm"], v_motor=PI.motor_command(v, cfg["calib"]), E0=bump_init(center_rad=head[0]))


def acquire(job, cfg, v_full, starts, win):
    """预学习：用本果蝇其他窗口拼成 acq_s 秒、全部正确、固定学习率，得到“已部分学会”的 B 地图。"""
    others = [s for k, s in enumerate(starts) if k != job["window"]]
    v = np.concatenate([v_full[s:s + win] for s in others])[: int(round(job["acq_s"] / DT))]
    v = np.ascontiguousarray(v)
    da = inputs.dopamine(v, burn_in=v_full[:int(30 / DT)]) / 2.1 * job["eta_scale"]
    head = cue_path(v)
    muB = np.ascontiguousarray(head + OFFSET)
    T = len(v)
    idx = _common.bin_end_index(T)
    opp = presyn_opportunity(_common.cue_activity(muB[idx], np.ones(len(idx))))
    eta, _ = build_rate("fixed", da, v, opp)
    lab = np.ones(len(idx), dtype=np.int64)
    W0 = W_vis_original() if job["ref"] == "A" else W_vis_init("uniform", w0=job["w0"])
    return network({**job, "regime": "all_valid"}, v, da, head, muB, lab, eta, cfg, W0)["WB"]


_PROBE_CACHE = {}


def probe(W, cfg, key=None):
    if key is not None and key in _PROBE_CACHE:
        return _PROBE_CACHE[key]
    out = probe_metrics(*frozen_probe(W, Wpen=cfg["Wpen"], motor=cfg["motor"], prm=cfg["prm"])[:2],
                        target_offset_deg=60.0)
    if key is not None:
        _PROBE_CACHE[key] = out
    return out


def job_info(job, out_dir):
    fly = job["fly"]
    cfg = PI.get(job["pi"], job["calib"] or None) if job["ref"] == "pi" else PI.get("orig_npy")
    v_full = inputs.fly_velocity(fly)
    win = int(round(job["win_s"] / DT))
    starts = inputs.window_starts(len(v_full), win, job["n_win"], skip_steps=int(5 / DT))
    v, burn = inputs.window_with_burnin(v_full, starts[job["window"]], win, int(30 / DT))
    da = inputs.dopamine(v, burn_in=burn) / 2.1 * job["eta_scale"]
    rng = np.random.default_rng(10_000 * inputs.FLIES.index(fly) + job["window"])
    head, muB, valid, labels, precision = make_task(job, v, rng)
    init = job["init"]
    if init == "acquire":
        WB0, key = W_vis_original(), "acquire"
    elif init == "uniform":
        WB0, key = W_vis_init("uniform", w0=job["w0"]), f"uniform{job['w0']}"
    elif init == "acquired":
        WB0, key = acquire(job, cfg, v_full, starts, win), None
    elif init.startswith("file:"):
        WB0, key = np.load(init[5:])["W_final"], init
    else:
        raise ValueError(init)
    T = len(v)
    idx = _common.bin_end_index(T)
    opp = presyn_opportunity(_common.cue_activity(muB[idx], np.ones(len(idx))))
    gate = map_gate(W_vis_original(), WB0, head[idx], muB[idx]) if job["rule"] in MAP_RULES else None
    da_alt = {}
    if job["rule"].startswith("DA_k"):
        da_alt[job["rule"][4:]] = inputs.dopamine(v, burn_in=burn, speedup=float(job["rule"][4:])) / 2.1 * job["eta_scale"]
    eta, info = build_rate(job["rule"], da, v, opp, valid=valid, precision=precision, gate_bin=gate, da_alt=da_alt)
    r = network(job, v, da, head, muB, labels, eta, cfg, WB0)
    pm0 = probe(WB0, cfg, key)
    pm = probe(r["WB"], cfg)
    steps = r["rec_steps"]
    d = wrap_deg(np.degrees(r["phase"]) - np.degrees(head[steps - 1]))
    upd = r["upd_lab"]
    nom = bin_means(eta) * opp
    lab_valid = labels == 1
    row = {**{k: pm[k] for k in ("rmse_target", "mean_shift_vs_target", "rmse_free")},
           "rmse_target_init": pm0["rmse_target"], "delta_rmse": pm["rmse_target"] - pm0["rmse_target"],
           "track_rmse_vs_heading": _common.rms(d), "upd_total": float(r["upd_tot"]),
           "upd_frac_label1": float(upd[1] / max(upd.sum(), 1e-30)),
           "upd_frac_label2": float(upd[2] / max(upd.sum(), 1e-30)),
           "nominal_frac_label1": float(nom[lab_valid].sum() / max(nom.sum(), 1e-30)),
           "mean_eta": info["mean_eta"], "peak_eta": info["peak_eta"],
           "valid_speed": float(np.mean(np.abs(v[valid]))) if valid.any() else float("nan"),
           "invalid_speed": float(np.mean(np.abs(v[~valid]))) if (~valid).any() else float("nan")}
    np.savez_compressed(out_dir / f"{job['name']}.npz", W_init=WB0, W_final=r["WB"], upd_R=r["upd_R"],
                        eta_10ms=eta[BIN - 1::BIN].astype(np.float32))
    return row


def out_dir(args):
    sub = "acquired" if args.tag in ("repair", "acquired") else ("main" if args.tag == "main" else args.tag)
    return DATA_DIR / "cue_timing" / (sub + ("_quick" if getattr(args, "quick", False) else ""))


def cmd_run(args):
    flies, regimes, rules, n_win, win_s = args.flies, args.regimes, list(args.rules), args.n_win, args.win_s
    if args.map_gate:
        rules += [r for r in MAP_RULES if r not in rules]
    if args.quick:
        flies, regimes, rules, n_win, win_s = flies[:2], ["high_valid", "blur"], ["none", "fixed", "DA"], 1, 20.0
    jobs = []
    for fly in flies:
        for w in range(n_win):
            for regime in regimes:
                for rule in rules:
                    if rule == "oracle" and regime == "all_valid":
                        continue
                    if rule == "oracle" and regime == "blur":
                        rule_eff = "precision"
                    else:
                        rule_eff = rule
                    jobs.append(dict(name=f"{fly}_w{w}_{regime}_{rule}", fly=fly, window=w, regime=regime,
                                     rule=rule_eff, rule_label=rule, n_win=n_win, win_s=win_s,
                                     eta_scale=args.eta_scale, init=args.init, w0=args.w0, acq_s=args.acq_s,
                                     blur_k=args.blur_k, ref=args.ref, pi=args.pi, calib=args.calib))
    run_jobs(jobs, job_info, out_dir(args), args.workers)


def cmd_analyze(args):
    import pandas as pd

    from hdx.stats import holm, paired
    od = out_dir(args)
    df = collect(od)
    if df.empty:
        print("没有结果")
        return
    df["rule"] = df["rule_label"]
    sh = df[df.rule.str.startswith("DA_s")]
    if len(sh):
        sm = sh.groupby(["fly", "window", "regime"])[["rmse_target", "upd_frac_label1"]].mean().reset_index()
        sm["rule"] = "DA_shift_mean"
        df = pd.concat([df, sm], ignore_index=True)
    means = df.groupby(["regime", "rule"]).rmse_target.mean().unstack("regime").round(3)
    print("== 冻结 B 地图相对目标的 RMSE（度，先窗口后果蝇平均）==\n" + means.to_string())
    rows = []
    for regime, sub in df.groupby("regime"):
        for b in ["DA", "DA_k10", "speed", "DA_shift_mean", "oracle", "none", *MAP_RULES]:
            out = paired(sub, "fly", "rule", "rmse_target", "fixed", b)
            if out:
                rows.append({"regime": regime, **out})
    # 交互：(DA − fixed)_high − (DA − fixed)_low，以果蝇为单位
    piv = df[df.regime.isin(["high_valid", "low_valid"])].groupby(["fly", "regime", "rule"]).rmse_target.mean()
    for b in ["DA", "DA_k10", "speed"]:
        try:
            d = ((piv.xs(("high_valid", b), level=("regime", "rule")) - piv.xs(("high_valid", "fixed"), level=("regime", "rule")))
                 - (piv.xs(("low_valid", b), level=("regime", "rule")) - piv.xs(("low_valid", "fixed"), level=("regime", "rule"))))
            tmp = pd.DataFrame({"fly": d.index, "rule": "x", "v": d.values})
            tmp2 = tmp.assign(rule="zero", v=0.0)
            out = paired(pd.concat([tmp, tmp2]), "fly", "rule", "v", "zero", "x")
            out["contrast"] = f"交互：({b}−fixed)_high − ({b}−fixed)_low"
            rows.append({"regime": "interaction", **out})
        except KeyError:
            pass
    con = pd.DataFrame(rows)
    fam = con.contrast.isin(["DA − fixed"]) | con.regime.eq("interaction")
    con.loc[fam, "p_holm"] = holm(con.loc[fam, "p_wilcoxon"].to_numpy())
    con.round(4).to_csv(od / "contrasts.csv", index=False, encoding="utf-8-sig")
    means.to_csv(od / "rmse_means.csv", encoding="utf-8-sig")
    print("== 配对比较（b − a，负值 = b 更好；n = 果蝇数）==\n" + con.round(3).to_string())


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = ap.add_subparsers(dest="cmd", required=True)
    r = sub.add_parser("run")
    r.add_argument("--regimes", nargs="+", default=REGIMES, choices=REGIMES)
    r.add_argument("--rules", nargs="+", default=RULES)
    r.add_argument("--map-gate", action="store_true")
    r.add_argument("--win-s", type=float, default=120.0)
    r.add_argument("--n-win", type=int, default=4)
    r.add_argument("--eta-scale", type=float, default=1.0)
    r.add_argument("--init", default="acquire", help="acquire | uniform | acquired | file:<npz>")
    r.add_argument("--w0", type=float, default=0.25)
    r.add_argument("--acq-s", type=float, default=360.0)
    r.add_argument("--blur-k", type=float, default=0.2, help="blur：位置噪声 SD (deg) = blur_k × |v| (deg/s)")
    r.add_argument("--ref", default="A", choices=["A", "pi"])
    r.add_argument("--pi", default=PI.DEFAULT, choices=list(PI.VARIANTS))
    r.add_argument("--calib", default="")
    r.add_argument("--flies", nargs="+", default=inputs.FLIES)
    r.add_argument("--tag", default="main")
    r.add_argument("--quick", action="store_true")
    r.add_argument("--workers", type=int, default=1)
    a = sub.add_parser("analyze")
    a.add_argument("--tag", default="main")
    a.add_argument("--quick", action="store_true")
    args = ap.parse_args()
    (cmd_run if args.cmd == "run" else cmd_analyze)(args)


if __name__ == "__main__":
    main()

"""基线与标定路径积分（PEN）通路下的从零形成视觉地图比较（Supplementary Fig. 2）。

单视觉线索；R→EPG 从均匀权重开始（视觉只给全局抑制、不含位置信息）；路径积分用 --pi 选择的实现，
并给出 uniform 场景下的速度标定 --calib。

预实验（f25，90 s）显示：地图在第一次扫过整个环（约 20 s）时成形，之后缓慢精化。因此每只果蝇做多个
“形成期”：把记录循环平移到不同起点（--starts，默认 0/150/300/450 s），每段 --max-s（默认 300 s）；
先在果蝇内平均，再做 n=8 的配对比较。

规则：none fixed DA DA_k3 DA_k10 DA_s30 DA_s90 DA_s150 speed const_low
  DA_k3 / DA_k10：DA 方程的释放与摄取同时加快 3 / 10 倍（稳态相同，时间常数约 7 s → 2.3 / 0.7 s）
  除 none、const_low 外都按突触前学习机会与 DA 匹配；const_low = 匹配常数的 1/3。
主要指标（运行前确定）：probe_rmse_mean = 在 --probe-times（默认 30/60/120/300 s）冻结权重、16 方向探针的
去偏移 RMSE 的平均（兼顾形成速度与最终质量）。次要：各时刻探针、最终地图残差、跟踪误差、按速度分档的更新分配。

  python experiments/pi_comparison.py run --quick
  python experiments/pi_comparison.py run --pi lin_x3_fast --calib data/path_integration/calib_lin_x3_fast_uniform0.25.json --workers 12
  python experiments/pi_comparison.py analyze
  python experiments/pi_comparison.py run --pi orig_npy --tag origpi --workers 12          # 对照：原模型路径积分
  python experiments/pi_comparison.py run --ref-amp 4 --ref-drift 2 --tag idealpi --workers 12   # 唯象参考
"""
import argparse

import _common
import numpy as np

from hdx import DATA_DIR, inputs
from hdx import pi as PI
from hdx.params import BIN, DT, P_NAMES
from hdx.probes import circ_mean_deg, frozen_probe, map_from_weights, probe_metrics, wrap_deg
from hdx.runner import collect, run_jobs
from hdx.signals import bin_means, build_rate, presyn_opportunity
from hdx.sim import bump_init, cue_path, run
from hdx.weights import W_vis_init

RULES = ["none", "fixed", "DA", "DA_k3", "DA_k10", "DA_s30", "DA_s90", "DA_s150", "speed", "const_low"]
PRIMARY = "probe_rmse_mean"
FAMILY = ["DA", "DA_k3", "DA_k10", "speed"]          # 主要检验族：各自 − fixed；另加 DA − DA_shift_mean
SECONDARY = ["rmse_free_final", "map_resid_sd_deg", "map_consistency", "track_rmse", "upd_frac_fast",
             "upd_frac_slow"]


def schedule(nb, job):
    if job["schedule"] == "light":
        return np.ones(nb)
    on, off = int(job["light_s"] / (DT * BIN)), int(job["dark_s"] / (DT * BIN))
    cyc = np.r_[np.ones(on), np.zeros(off)]
    return np.tile(cyc, nb // len(cyc) + 1)[:nb]


def job_map(job, out_dir):
    fly = job["fly"]
    cfg = PI.get(job["pi"], job["calib"] or None)
    v_full = inputs.fly_velocity(fly)
    if job["tile"] > 1:
        v_full = np.tile(v_full, job["tile"])
    s0 = int(round(job["start_s"] / DT)) % len(v_full)
    v_roll = np.roll(v_full, -s0)                       # 把记录循环平移，使本段从 start_s 开始
    T = len(v_full) if job["max_s"] <= 0 else min(len(v_full), int(round(job["max_s"] / DT)))
    v = np.ascontiguousarray(v_roll[:T])
    burn = v_roll[-int(30 / DT):]                         # 本段之前的 30 s 用于 DA 预热
    nb = -(-T // BIN)
    da = inputs.dopamine(v, burn_in=burn) / 2.1 * job["eta_scale"]
    da_alt = {}
    if job["rule"].startswith("DA_k"):
        da_alt[job["rule"][4:]] = inputs.dopamine(v, burn_in=burn, speedup=float(job["rule"][4:])) / 2.1 * job["eta_scale"]
    mu = cue_path(v)
    vis = schedule(nb, job)
    opp = presyn_opportunity(_common.cue_activity(mu[_common.bin_end_index(T)], vis))
    labels = _common.speed_labels(v, (10, 60))
    eta, info = build_rate(job["rule"], da, v, opp, da_alt=da_alt)
    seed = 100 * inputs.FLIES.index(fly) + int(job["start_s"]) % 97
    W0 = W_vis_init(job["init"], w0=job["w0"], seed=seed)
    prm = cfg["prm"].copy()
    ref_mu = None
    if job["ref_amp"] > 0:          # 唯象路径积分：参考电流中心 = 真实朝向 + 布朗漂移
        rng = np.random.default_rng(1000 + seed)
        step = np.sqrt(2 * job["ref_drift"] * DT * BIN) * rng.standard_normal(nb)
        ref_mu = mu + np.deg2rad(np.repeat(np.cumsum(step), BIN)[:T])
        prm[P_NAMES.index("ref_amp")] = job["ref_amp"]
    snap_every = int(round(job["snap_s"] / DT))
    r = run(v, eta, WB0=W0, muB=mu, visB=vis, Wpen=cfg["Wpen"], motor=cfg["motor"], prm=prm,
            v_motor=PI.motor_command(v, cfg["calib"]), labels=labels, n_labels=3,
            snap_every=snap_every, E0=bump_init(center_rad=mu[0]), ref_mu=ref_mu)
    snaps = r["snaps"]
    final = map_from_weights(r["WB"])
    tc = [map_from_weights(S) for S in snaps] + [final]
    # 多时刻冻结探针（终点探针只算一次）
    cues_f, resp_f, _ = frozen_probe(r["WB"], Wpen=cfg["Wpen"], motor=cfg["motor"], prm=cfg["prm"])
    pm_final = probe_metrics(cues_f, resp_f)
    probes = {}
    for pt in job["probe_times"]:
        if pt >= T * DT - 1e-9:
            probes[f"probe_rmse_t{int(round(T * DT))}"] = pm_final["rmse_free"]
            continue
        k = min(int(round(pt / job["snap_s"])), len(snaps) - 1)
        cues, resp, _ = frozen_probe(snaps[k], Wpen=cfg["Wpen"], motor=cfg["motor"], prm=cfg["prm"])
        probes[f"probe_rmse_t{int(round(k * job['snap_s']))}"] = probe_metrics(cues, resp)["rmse_free"]
    # 训练末段跟踪误差（去偏移，只算有光的时段）
    steps = r["rec_steps"]
    d = wrap_deg(np.degrees(r["phase"]) - np.degrees(mu[steps - 1]))
    lit = vis[np.minimum((steps - 1) // BIN, nb - 1)] > 0
    k = max(len(d) // 5, 1)
    dl = d[-k:][lit[-k:]] if lit[-k:].any() else d[-k:]
    off = circ_mean_deg(dl)
    # 学习率的时间结构：峰均比、与 |v| 的相关、名义学习量在三档速度的分配
    eb = bin_means(eta)
    vb = bin_means(np.abs(v))
    nom = eb * opp
    upd = r["upd_lab"]
    row = {**final, **probes,
           PRIMARY: float(np.mean(list(probes.values()))),
           "rmse_free_final": pm_final["rmse_free"], "probe_consistency_final": pm_final["probe_consistency"],
           "track_rmse": _common.rms(wrap_deg(dl - off)), "track_offset": off,
           "upd_total": float(r["upd_tot"]),
           "upd_frac_slow": float(upd[0] / max(upd.sum(), 1e-30)),
           "upd_frac_mid": float(upd[1] / max(upd.sum(), 1e-30)),
           "upd_frac_fast": float(upd[2] / max(upd.sum(), 1e-30)),
           "nominal_frac_slow": float(nom[labels == 0].sum() / max(nom.sum(), 1e-30)),
           "nominal_frac_fast": float(nom[labels == 2].sum() / max(nom.sum(), 1e-30)),
           "eta_peak_over_mean": float(eta.max() / eta.mean()) if eta.mean() > 0 else float("nan"),
           "eta_speed_corr": float(np.corrcoef(eb, vb)[0, 1]) if eb.std() > 0 else float("nan"),
           "update_R_cv": float(np.std(r["upd_R"]) / max(np.mean(r["upd_R"]), 1e-30)),
           "mean_eta": info["mean_eta"], "peak_eta": info["peak_eta"], "duration_s": T * DT,
           "tc_map_consistency": [float(m["map_consistency"]) for m in tc],
           "tc_map_resid_sd": [float(m["map_resid_sd_deg"]) for m in tc], "tc_step_s": job["snap_s"]}
    np.savez_compressed(out_dir / f"{job['name']}.npz", W_init=W0, W_final=r["WB"],
                        snaps=snaps.astype(np.float32), upd_R=r["upd_R"], probe_cues=cues_f, probe_resp=resp_f,
                        phase=r["phase"][::5].astype(np.float32), heading=mu[steps - 1][::5].astype(np.float32),
                        eta_10ms=eb.astype(np.float32))
    return row


def out_dir(args):
    sub = "baseline" if args.tag in ("origpi", "baseline") else ("calibrated" if args.tag in ("main", "calibrated") else args.tag)
    return DATA_DIR / "pi_comparison" / (sub + ("_quick" if getattr(args, "quick", False) else ""))


def cmd_run(args):
    flies, rules, starts, max_s = args.flies, args.rules, args.starts, args.max_s
    probe_times, snap_s = args.probe_times, args.snap_s
    if args.quick:
        flies, rules, starts, max_s = flies[:2], ["fixed", "DA", "DA_k10"], [0.0], 30.0
        probe_times, snap_s = [10.0, 30.0], 5.0
    jobs = [dict(name=f"{fly}_s{int(start)}_{rule}", fly=fly, start_s=float(start), rule=rule, pi=args.pi,
                 calib=args.calib, init=args.init, w0=args.w0, eta_scale=args.eta_scale, tile=args.tile,
                 max_s=max_s, schedule=args.schedule, light_s=args.light_s, dark_s=args.dark_s,
                 ref_amp=args.ref_amp, ref_drift=args.ref_drift, snap_s=snap_s, probe_times=list(probe_times))
            for fly in flies for start in starts for rule in rules]
    run_jobs(jobs, job_map, out_dir(args), args.workers)


def cmd_analyze(args):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    import pandas as pd

    from hdx.stats import holm, paired
    od = out_dir(args)
    df = collect(od)
    if df.empty:
        print("没有结果")
        return
    probe_cols = sorted([c for c in df.columns if c.startswith("probe_rmse_t")], key=lambda c: int(c[12:]))
    metrics = [PRIMARY, *probe_cols, *SECONDARY]
    shifts = df[df.rule.str.startswith("DA_s")]
    if len(shifts):
        sm = shifts.groupby(["fly", "start_s"])[metrics].mean().reset_index()
        sm["rule"] = "DA_shift_mean"
        df = pd.concat([df, sm], ignore_index=True)
    per_fly = df.groupby(["rule", "fly"])[metrics].mean()
    table = per_fly.groupby("rule").mean().round(3)
    print("== 各规则均值（先在果蝇内平均 starts，再平均 8 只果蝇）==\n" + table.to_string())
    diag = df[df.rule.isin(RULES)].groupby("rule")[["eta_peak_over_mean", "eta_speed_corr", "nominal_frac_fast",
                                                     "upd_frac_fast", "upd_frac_slow"]].mean().round(3)
    print("\n== 学习率时间结构与更新分配 ==\n" + diag.to_string())
    rows = []
    for metric in metrics:
        for b in [*FAMILY, "DA_shift_mean", "const_low", "none"]:
            out = paired(df, "fly", "rule", metric, "fixed", b)
            if out:
                rows.append(out)
        out = paired(df, "fly", "rule", metric, "DA_shift_mean", "DA")
        if out:
            rows.append(out)
    con = pd.DataFrame(rows)
    fam = (con.metric == PRIMARY) & (con.contrast.isin([f"{b} − fixed" for b in FAMILY] + ["DA − DA_shift_mean"]))
    con.loc[fam, "p_holm"] = holm(con.loc[fam, "p_wilcoxon"].to_numpy())
    con.round(4).to_csv(od / "contrasts.csv", index=False, encoding="utf-8-sig")
    table.to_csv(od / "rule_means.csv", encoding="utf-8-sig")
    print("\n== 主要检验族（probe_rmse_mean，b − a，负值 = b 更好；n = 果蝇数）==\n"
          + con[fam].round(3).to_string())

def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = ap.add_subparsers(dest="cmd", required=True)
    r = sub.add_parser("run")
    r.add_argument("--pi", default=PI.DEFAULT, choices=list(PI.VARIANTS))
    r.add_argument("--calib", default="")
    r.add_argument("--init", default="uniform", choices=["uniform", "random", "shuffled"])
    r.add_argument("--w0", type=float, default=0.25)
    r.add_argument("--eta-scale", type=float, default=1.0, help="所有条件统一放大学习率")
    r.add_argument("--tile", type=int, default=1)
    r.add_argument("--starts", type=float, nargs="+", default=[0.0, 150.0, 300.0, 450.0],
                   help="每只果蝇的形成期起点（s，记录循环平移）")
    r.add_argument("--max-s", type=float, default=300.0, help="每个形成期的时长 (s)")
    r.add_argument("--probe-times", type=float, nargs="+", default=[30.0, 60.0, 120.0, 300.0],
                   help="做冻结探针的时刻 (s)，须为 --snap-s 的整数倍")
    r.add_argument("--snap-s", type=float, default=10.0)
    r.add_argument("--schedule", default="light", choices=["light", "lightdark"])
    r.add_argument("--light-s", type=float, default=40.0)
    r.add_argument("--dark-s", type=float, default=20.0)
    r.add_argument("--ref-amp", type=float, default=0.0)
    r.add_argument("--ref-drift", type=float, default=0.0, help="唯象参考的扩散系数 (deg^2/s)")
    r.add_argument("--rules", nargs="+", default=RULES)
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

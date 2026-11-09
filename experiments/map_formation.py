"""从零形成视觉地图的主实验套件（学习率扫描、确认性比较、R 通道分配、门控动力学与路径积分扰动）。

包含五个实验套件（--suite）：

  frontier  学习率扫描（先跑）：fixed / DA_k10 / DA_k10_s30 / vabs × eta_scale 1/27…3。
            报告早期误差、晚期误差、探针曲线 AUC、达到阈值的最早观测时刻、描述性 Pareto 比较。
            给出 fixed 晚期误差最小的候选学习率 s*；此处的扫描、比较均为探索性。
  confirm   确认性检验：补上快 DA 的时间平移对照（DA_k10_s15/30/60/90）和 Fisher 2022 的 η∝|v|，600 s。
  kinetics  时间核：DA_k1…k100、瞬时稳态 Dss、|v| 及其低通、v²、二值 move10、DA_k10 的小幅提前/延后。
            区分“分级强调快转”与“转动后约 1 s 的学习窗口”。
  alloc     分配 vs 时序：alloc_DA_k10 用常数学习率 + 每个 R 的固定局部门控，使每个朝向分到的学习量与
            DA_k10 相同，但没有任何时间结构（Fisher 2022 的“过度学习驻留方向”解释）。
  pinoise   参考可靠性的双分离：PI 加性噪声 / 乘性噪声 / 增益误差 / 理想参考。
            预设 add 斜率 < 0，mul 斜率 > 0；两个斜率按 Holm 校正，其余探索性。

命令（--quick 冒烟测试；正式运行加 --workers）：
  python experiments/map_formation.py run --suite frontier --quick
  python experiments/map_formation.py run --suite frontier --workers 12
  python experiments/map_formation.py analyze --suite frontier
  python experiments/map_formation.py run --suite confirm --scales <s*> --workers 12
  python experiments/map_formation.py analyze --suite confirm
  python experiments/map_formation.py noisecal --workers 12      # 噪声档位对应的路径积分误差（先于 pinoise）
所有套件默认用 lin_x3_fast + uniform 标定；--rules / --scales / --noises / --starts 可覆盖套件默认值。
结果保存在 data/map_formation/<suite>[_tag]/。
"""
import argparse
import re

import _common
import numpy as np

from hdx import DATA_DIR, inputs
from hdx import pi as PI
from hdx.params import BIN, DT, P_NAMES
from hdx.probes import circ_mean_deg, frozen_probe, map_from_weights, probe_metrics, wrap_deg
from hdx.runner import collect, run_jobs
from hdx.signals import bin_means, build_rate, presyn_gate, speedup_needed
from hdx.sim import bump_init, cue_path, run
from hdx.weights import W_vis_init

CALIB = "data/path_integration/calib_lin_x3_fast_uniform0.25.json"
PT_LONG = [10.0, 30.0, 60.0, 120.0, 300.0, 600.0]
PT_SHORT = [10.0, 30.0, 60.0, 120.0, 300.0]
STARTS = [0.0, 150.0, 300.0, 450.0]
SUITES = {
    "frontier": dict(rules=["fixed", "DA_k10", "DA_k10_s30", "vabs"],
                     scales=[1 / 27, 1 / 9, 1 / 3, 1.0, 3.0], noises=["clean"], max_s=600.0, tile=2,
                     probe_times=PT_LONG),
    "confirm": dict(rules=["none", "fixed", "const_low", "DA", "DA_k10", "DA_k10_s15", "DA_k10_s30",
                           "DA_k10_s60", "DA_k10_s90", "vabs", "vabs_s30", "speed"],
                    scales=[1.0], noises=["clean"], max_s=600.0, tile=2, probe_times=PT_LONG),
    "kinetics": dict(rules=["fixed", "DA", "DA_k3", "DA_k10", "DA_k30", "DA_k100", "Dss", "vabs", "v2", "speed",
                            "move10", "vabs_lp0.3", "vabs_lp0.7", "vabs_lp2.3", "vabs_lp7",
                            "DA_k10_s-1", "DA_k10_s-0.5", "DA_k10_s0.5", "DA_k10_s1", "DA_k10_s2", "DA_k10_s5",
                            "DA_k10_s30"],
                     scales=[1.0], noises=["clean"], max_s=300.0, tile=1, probe_times=PT_SHORT),
    "alloc": dict(rules=["fixed", "DA_k10", "alloc_DA_k10", "vabs", "alloc_vabs", "alloc_eq", "move10"],
                  scales=[1.0], noises=["clean"], max_s=600.0, tile=2, probe_times=PT_LONG),
    "pinoise": dict(rules=["fixed", "DA_k10", "DA_k10_s30", "vabs"],
                    scales=[1.0], noises=["clean", "add5", "add10", "add20", "mul0.15", "mul0.3", "mul0.6",
                                          "gain0.85", "gain0.7", "ref4"],
                    max_s=300.0, tile=1, probe_times=PT_SHORT),
}
# 预设分析方案：冻结探针 late RMSE 是主指标；frontier 只做学习率筛选与描述性 Pareto 分析。
# 确认性检验：每个 suite 一组完整预设比较，同一 suite 请只使用一个预先固定的 eta_scale。
# 方向 negative/positive 表示预设更小/更大；two-sided 表示只检验差异而不预设方向。
PRIMARY = "probe_rmse_late"  # 120、300、600 s（短程套件为 120、300 s）的探针 RMSE 平均
FAMILIES = {
    "confirm": {
        "DA_k10 − fixed": "negative",
        "DA_k10 − DA_k10_shiftmean": "negative",
        "vabs − fixed": "two-sided",
    },
    "alloc": {
        "DA_k10 − alloc_DA_k10": "negative",
        "alloc_DA_k10 − fixed": "two-sided",
    },
    "frontier": {},  # 扫描 / 选择 s* 在同一数据集完成，禁止标为确认性检验
    "kinetics": {},
    "pinoise": {},  # 在 noise_slope_tests.csv 中处理两个预设斜率
}
PINOISE_FAMILY = {"add": "negative", "mul": "positive"}
PINOISE_REQUIRED = {
    "add": {"clean", "add5", "add10", "add20"},
    "mul": {"clean", "mul0.15", "mul0.3", "mul0.6"},
}
PINOISE_MAX = {"add": 20.0, "mul": 0.6, "gain": 0.3}
MIN_INDEPENDENT_UNITS = 8
DECISION = ("同一预设检验族完整、同一学习率、n≥8 独立果蝇、"
            "双侧配对 t 检验的 Holm p<0.05、双侧 Wilcoxon p<0.05，"
            "且 ≥7/8 果蝇方向一致；单向假说须与预设方向一致")


# ---------------------------------------------------------------- 噪声与学习率
def parse_noise(label):
    """clean | add<deg/s> | mul<frac> | gain<g> | ref<amp> | refd<amp>_<drift>"""
    out = dict(pin_add=0.0, pin_mul=0.0, pin_gain=1.0, ref_amp=0.0, ref_drift=0.0)
    if label == "clean":
        return out
    m = re.fullmatch(r"(add|mul|gain|ref)(\d+(?:\.\d+)?)", label)
    if m:
        key = {"add": "pin_add", "mul": "pin_mul", "gain": "pin_gain", "ref": "ref_amp"}[m.group(1)]
        out[key] = float(m.group(2))
        return out
    m = re.fullmatch(r"refd(\d+(?:\.\d+)?)_(\d+(?:\.\d+)?)", label)
    if m:
        out["ref_amp"], out["ref_drift"] = float(m.group(1)), float(m.group(2))
        return out
    raise ValueError(f"无法解析噪声条件 {label!r}")


def ou_unit(nb, tau_s, rng):
    """10 ms 分辨率的单位方差 OU 过程。"""
    rho = np.exp(-DT * BIN / tau_s)
    z = rng.standard_normal(nb)
    x = np.empty(nb)
    x[0] = z[0]
    c = np.sqrt(1 - rho ** 2)
    for i in range(1, nb):
        x[i] = rho * x[i - 1] + c * z[i]
    return x


def motor_with_noise(v, cfg, job, fly_idx):
    """真实角速度 → 送入 PEN 的速度（增益误差、乘性与加性 OU 噪声，然后标定）。
    噪声只取决于果蝇与形成期，所有规则、所有学习率共用同一实现（配对设计、公共随机数）。"""
    nb = -(-len(v) // BIN)
    vc = np.asarray(v, dtype=float) * job["pin_gain"]
    if job["pin_mul"] > 0:
        xi = ou_unit(nb, job["pin_tau"], np.random.default_rng(20_000 + 100 * fly_idx + int(job["start_s"])))
        vc = vc * np.maximum(1.0 + job["pin_mul"] * np.repeat(xi, BIN)[:len(v)], 0.0)
    if job["pin_add"] > 0:
        xi = ou_unit(nb, job["pin_tau"], np.random.default_rng(30_000 + 100 * fly_idx + int(job["start_s"])))
        vc = vc + job["pin_add"] * np.repeat(xi, BIN)[:len(v)]
    return PI.motor_command(vc, cfg["calib"]), vc


def alloc_rate(rule, da, v, burn, pre, opp):
    """离线空间分配控制：保持总名义学习机会预算一致，局部增益在整次形成期恒定。

    alloc_<rule> 目标：让每个 R 的 ∑_t eta(t)·pre_j(t) 与来源规则相等。
    若因稀有方向门槛或 50 倍局部增益截断而无法精确满足，会记录误差，不隐瞒。
    alloc_eq：所有 R 分配相同总名义机会，不追求与 DA 每个 R 逐一匹配。
    """
    occ = pre.sum(axis=0)
    visited = occ > 1e-3 * occ.max() if np.any(occ > 0) else np.zeros_like(occ, dtype=bool)
    if rule == "alloc_eq":
        target = np.ones_like(occ)
        source_target = None
    else:
        src = rule[len("alloc_"):]
        eta_src, _ = build_rate(src, da, v, opp, v_burn=burn)
        target = (bin_means(eta_src)[:, None] * pre).sum(axis=0)
        source_target = target.copy()
    raw = target / np.maximum(occ, 1e-9)
    med = float(np.median(raw[visited])) if visited.any() else 1.0
    lg = np.where(visited, np.clip(raw / max(med, 1e-20), 0.0, 50.0), 0.0)
    ref = float(np.dot(bin_means(da), opp))
    got = float(np.dot(occ, lg))
    scale = ref / got if got > 0 else 0.0
    eta = np.full(len(da), scale)
    delivered = scale * occ * lg
    l1_error = (float(np.sum(np.abs(delivered - source_target)) / max(np.sum(source_target), 1e-30))
                if source_target is not None else float("nan"))
    max_error = (float(np.max(np.abs(delivered - source_target)) / max(np.sum(source_target), 1e-30))
                 if source_target is not None else float("nan"))
    info = {
        "rule": rule, "budget_ref": ref, "scale": scale, "mean_eta": scale, "peak_eta": scale,
        "lg_cv": float(lg[visited].std() / max(lg[visited].mean(), 1e-12)) if visited.any() else float("nan"),
        "alloc_l1_relative_error": l1_error,
        "alloc_max_abs_error_over_budget": max_error,
        "alloc_match_ok": bool(l1_error <= 0.01) if source_target is not None else None,
        "alloc_capped_frac": float(np.mean(lg[visited] >= 50.0)) if visited.any() else float("nan"),
        "alloc_unvisited_target_frac": (float(np.sum(source_target[~visited]) / max(np.sum(source_target), 1e-30))
                                        if source_target is not None else float("nan")),
    }
    # 内核将 (1,n) 视为“不启用局部门控”，用双行常量使整个时程应用相同局部增益。
    return eta, info, np.ascontiguousarray(np.vstack([lg, lg]))


def schedule(nb, job):
    if job["schedule"] == "light":
        return np.ones(nb)
    on, off = int(job["light_s"] / (DT * BIN)), int(job["dark_s"] / (DT * BIN))
    cyc = np.r_[np.ones(on), np.zeros(off)]
    return np.tile(cyc, nb // len(cyc) + 1)[:nb]


# ---------------------------------------------------------------- 单个任务
def job_form(job, out_dir):
    fly = job["fly"]
    fidx = inputs.FLIES.index(fly)
    cfg = PI.get(job["pi"], job["calib"] or None)
    v_full = inputs.fly_velocity(fly)
    if job["tile"] > 1:
        v_full = np.tile(v_full, job["tile"])
    s0 = int(round(job["start_s"] / DT)) % len(v_full)
    v_roll = np.roll(v_full, -s0)
    T = len(v_full) if job["max_s"] <= 0 else min(len(v_full), int(round(job["max_s"] / DT)))
    v = np.ascontiguousarray(v_roll[:T])
    burn = np.ascontiguousarray(v_roll[-int(30 / DT):])
    nb = -(-T // BIN)
    da = inputs.dopamine(v, burn_in=burn) / 2.1 * job["eta_scale"]
    mu = cue_path(v)
    vis = schedule(nb, job)
    pre = presyn_gate(_common.cue_activity(mu[_common.bin_end_index(T)], vis))
    opp = pre.sum(axis=1)
    labels = _common.speed_labels(v, (10, 60))
    rule = job["rule"]
    local_gate = None
    if rule.startswith("alloc_"):
        eta, info, local_gate = alloc_rate(rule, da, v, burn, pre, opp)
    else:
        da_alt = {}
        key = speedup_needed(rule)
        if key is not None:
            da_alt[key] = inputs.dopamine(v, burn_in=burn, speedup=float(key)) / 2.1 * job["eta_scale"]
        eta, info = build_rate(rule, da, v, opp, da_alt=da_alt, v_burn=burn)
    W0 = W_vis_init(job["init"], w0=job["w0"], seed=100 * fidx + int(job["start_s"]) % 97)
    prm = cfg["prm"].copy()
    v_motor, v_cmd = motor_with_noise(v, cfg, job, fidx)
    ref_mu = None
    if job["ref_amp"] > 0:                       # 唯象参考：中心 = 真实朝向（+ 可选布朗漂移）
        rng = np.random.default_rng(1000 + 100 * fidx + int(job["start_s"]))
        step = np.sqrt(2 * job["ref_drift"] * DT * BIN) * rng.standard_normal(nb)
        ref_mu = mu + np.deg2rad(np.repeat(np.cumsum(step), BIN)[:T])
        prm[P_NAMES.index("ref_amp")] = job["ref_amp"]
    snap_every = int(round(job["snap_s"] / DT))
    r = run(v, eta, WB0=W0, muB=mu, visB=vis, Wpen=cfg["Wpen"], motor=cfg["motor"], prm=prm,
            v_motor=v_motor, labels=labels, n_labels=3, snap_every=snap_every,
            E0=bump_init(center_rad=mu[0]), ref_mu=ref_mu, local_gate=local_gate,
            record_E=bool(job.get("save_E", False)))
    snaps = r["snaps"]
    final = map_from_weights(r["WB"])
    tc = [map_from_weights(S) for S in snaps] + [final]
    cues_f, resp_f, _ = frozen_probe(r["WB"], Wpen=cfg["Wpen"], motor=cfg["motor"], prm=cfg["prm"])
    pm_final = probe_metrics(cues_f, resp_f)
    probes = {}
    for pt in job["probe_times"]:
        if pt >= T * DT - 1e-9:
            probes[int(round(T * DT))] = pm_final["rmse_free"]
            continue
        k = min(int(round(pt / job["snap_s"])), len(snaps) - 1)
        cues, resp, _ = frozen_probe(snaps[k], Wpen=cfg["Wpen"], motor=cfg["motor"], prm=cfg["prm"])
        probes[int(round(k * job["snap_s"]))] = probe_metrics(cues, resp)["rmse_free"]
    late = [x for t, x in probes.items() if t >= 120]
    early = [x for t, x in probes.items() if t <= 30]
    steps = r["rec_steps"]
    d = wrap_deg(np.degrees(r["phase"]) - np.degrees(mu[steps - 1]))
    lit = vis[np.minimum((steps - 1) // BIN, nb - 1)] > 0
    k = max(len(d) // 5, 1)
    dl = d[-k:][lit[-k:]] if lit[-k:].any() else d[-k:]
    off = circ_mean_deg(dl)
    eb = bin_means(eta)
    vb = bin_means(np.abs(v))
    nom = eb * opp
    upd = r["upd_lab"]
    ordered = sorted(probes.items())
    tprobe = np.array([t for t, _ in ordered], dtype=float)
    eprobe = np.array([x for _, x in ordered], dtype=float)
    reached = tprobe[eprobe <= job["formation_threshold_deg"]]
    # 首次到达阈值的观测时刻；没有跨过阈值则为 NaN，不把 600 s 当作已达成。
    formation_time = float(reached[0]) if len(reached) else float("nan")
    # AUC 是在观测时间点上的梯形积分/观察时长；不会暗示有连续采样的曲线。
    probe_auc = (float(np.sum(np.diff(tprobe) * 0.5 * (eprobe[:-1] + eprobe[1:])) / (tprobe[-1] - tprobe[0]))
                 if len(tprobe) > 1 and tprobe[-1] > tprobe[0] else float("nan"))
    row = {**final, **{f"probe_rmse_t{t}": x for t, x in probes.items()},
           "formation_hit": bool(len(reached)), "formation_time_s": formation_time,
           "probe_auc": probe_auc, "formation_threshold_deg": job["formation_threshold_deg"],
           "probe_rmse_mean": float(np.mean(list(probes.values()))),
           PRIMARY: float(np.mean(late)) if late else float("nan"),
           "probe_rmse_early": float(np.mean(early)) if early else float("nan"),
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
           "lg_cv": info.get("lg_cv", float("nan")),
           "alloc_l1_relative_error": info.get("alloc_l1_relative_error", float("nan")),
           "alloc_max_abs_error_over_budget": info.get("alloc_max_abs_error_over_budget", float("nan")),
           "alloc_match_ok": info.get("alloc_match_ok"),
           "alloc_capped_frac": info.get("alloc_capped_frac", float("nan")),
           "alloc_unvisited_target_frac": info.get("alloc_unvisited_target_frac", float("nan")),
           "tc_map_consistency": [float(m["map_consistency"]) for m in tc],
           "tc_map_resid_sd": [float(m["map_resid_sd_deg"]) for m in tc], "tc_step_s": job["snap_s"]}
    extra = {}
    if job.get("save_E", False):
        # Optional single-trial activity trace; omitted for all official suites by default.
        extra["E_rec"] = r["E_rec"].astype(np.float32)
        extra["rec_steps"] = r["rec_steps"].astype(np.int32)
        extra["phase_10ms"] = r["phase"].astype(np.float32)
        extra["heading_10ms"] = mu[r["rec_steps"] - 1].astype(np.float32)
    if job["save_snaps"]:
        extra["snaps"] = snaps.astype(np.float32)
    if job["pin_add"] > 0 or job["pin_mul"] > 0 or job["pin_gain"] != 1.0:
        extra["vcmd_10ms"] = bin_means(v_cmd).astype(np.float32)
    np.savez_compressed(out_dir / f"{job['name']}.npz", W_final=r["WB"], upd_R=r["upd_R"],
                        probe_cues=cues_f, probe_resp=resp_f,
                        phase=r["phase"][::5].astype(np.float32), heading=mu[steps - 1][::5].astype(np.float32),
                        eta_10ms=eb.astype(np.float32), v_10ms=bin_means(v).astype(np.float32), **extra)
    return row


# ---------------------------------------------------------------- 运行
def out_dir(args):
    name = args.suite + (f"_{args.tag}" if args.tag else "") + ("_quick" if getattr(args, "quick", False) else "")
    return DATA_DIR / "map_formation" / name


def fmt_scale(s):
    return f"{s:.4g}"


def cmd_run(args):
    S = SUITES[args.suite]
    rules = args.rules or S["rules"]
    scales = args.scales or S["scales"]
    noises = args.noises or S["noises"]
    starts = args.starts or STARTS
    flies = args.flies
    max_s = args.max_s or S["max_s"]
    tile = args.tile or S["tile"]
    probe_times = args.probe_times or S["probe_times"]
    snap_s = args.snap_s
    if args.quick:
        flies, starts, max_s, tile = flies[:2], starts[:1], 20.0, 1
        rules = [r for r in rules if r in ("fixed", "DA_k10", "DA_k10_s30", "alloc_DA_k10", "vabs")] or rules[:2]
        scales, noises = scales[:2], noises[:2]
        probe_times, snap_s = [10.0, 20.0], 5.0
    jobs = []
    for fly in flies:
        for start in starts:
            for sc in scales:
                for nz in noises:
                    for rule in rules:
                        jobs.append(dict(name=f"{fly}_s{int(start)}_{rule}_e{fmt_scale(sc)}_{nz}", suite=args.suite,
                                         fly=fly, start_s=float(start), rule=rule, eta_scale=float(sc), noise=nz,
                                         pi=args.pi, calib=args.calib, init=args.init, w0=args.w0, tile=tile,
                                         max_s=max_s, schedule=args.schedule, light_s=args.light_s,
                                         dark_s=args.dark_s, pin_tau=args.pin_tau, snap_s=snap_s,
                                         probe_times=list(probe_times), save_snaps=not args.no_snaps,
                                         save_E=bool(args.save_epg),
                                         formation_threshold_deg=float(args.formation_threshold),
                                         **parse_noise(nz)))
    run_jobs(jobs, job_form, out_dir(args), args.workers)


# ---------------------------------------------------------------- 分析
def add_shift_means(df, keys, metrics):
    """对每个基础规则 B，把 |平移| ≥ 15 s 的 B_s<sec> 平均成 B_shiftmean（零假设对照）。"""
    import pandas as pd
    from hdx.signals import parse_rule
    rows = []
    for rule in df.rule.unique():
        base, mods = parse_rule(rule)
        if len(mods) == 1 and mods[0][0] == "s" and abs(mods[0][1]) >= 15:
            rows.append((base, rule))
    out = [df]
    for base in sorted({b for b, _ in rows}):
        sub = df[df.rule.isin([r for b, r in rows if b == base])]
        sm = sub.groupby(keys)[metrics].mean().reset_index()
        sm["rule"] = f"{base}_shiftmean"
        out.append(sm)
    return pd.concat(out, ignore_index=True)


def contrasts_for(df, metric, pairs, unit="fly"):
    from hdx.stats import paired
    rows = []
    for b, a in pairs:
        o = paired(df, unit, "rule", metric, a, b)
        if o:
            rows.append(o)
    return rows


def _supports_direction(row, direction):
    """判断显著差异的方向是否符合事先写定的假说。"""
    n = int(row["n"])
    if n < MIN_INDEPENDENT_UNITS:
        return False
    required = int(np.ceil(n * (7 / 8)))
    if direction == "negative":
        return row["mean"] < 0 and row["n_neg"] >= required
    if direction == "positive":
        return row["mean"] > 0 and row["n_pos"] >= required
    if direction == "two-sided":
        return max(row["n_neg"], row["n_pos"]) >= required
    raise ValueError(f"未知方向 {direction}")


def apply_holm(con, family, metric):
    """仅当预设检验族完整时才作确认性判定；正反方向不会混为一谈。"""
    from hdx.stats import holm
    con = con.copy()
    con["family"] = False
    con["family_complete"] = False
    con["holm_p_t"] = float("nan")
    con["holm_p_wilcoxon"] = float("nan")
    con["meets_decision_rule"] = False
    fam = con.contrast.isin(family) & con.metric.eq(metric)
    con.loc[fam, "family"] = True
    present = con.loc[fam, "contrast"].value_counts()
    complete = (set(present.index) == set(family) and present.eq(1).all()
                and con.loc[fam, "p_t"].notna().all()
                and con.loc[fam, "p_wilcoxon"].notna().all())
    if not complete:
        return con
    con.loc[fam, "family_complete"] = True
    con.loc[fam, "holm_p_t"] = holm(con.loc[fam, "p_t"].to_numpy())
    con.loc[fam, "holm_p_wilcoxon"] = holm(con.loc[fam, "p_wilcoxon"].to_numpy())
    for idx, row in con.loc[fam].iterrows():
        ok = (row["holm_p_t"] < 0.05 and row["p_wilcoxon"] < 0.05
              and _supports_direction(row, family[row["contrast"]]))
        con.at[idx, "meets_decision_rule"] = bool(ok)
    return con


def frontier_analysis(df, means, od, lines):
    """探索性扫描：分别展示早期、晚期、AUC、达到阈值时间及与任意 fixed 档位的支配关系。"""
    import pandas as pd
    needed = {PRIMARY, "probe_rmse_early"}
    if not needed <= set(means.columns):
        lines.append("frontier：短程运行没有晚期探针，跳过 s* 和 Pareto 分析。")
        return None
    pts = means.reset_index()
    pts = pts[pts.noise.eq("clean")].copy()
    cols = ["eta_scale", "rule", "probe_rmse_early", PRIMARY]
    for c in ("probe_auc", "formation_time_s", "formation_hit"):
        if c in pts.columns:
            cols.append(c)
    pts = pts[cols].copy()
    # n_reached 按每只果蝇是否达阈值计算，再跨果蝇平均；不将未达到者的 NaN 当做零时间。
    if "formation_hit" in df:
        reach = (df[df.noise.eq("clean")].groupby(["eta_scale", "rule", "fly"])["formation_hit"]
                 .mean().groupby(["eta_scale", "rule"]).mean().rename("hit_fraction"))
        pts = pts.join(reach, on=["eta_scale", "rule"])
    fx = pts[pts.rule.eq("fixed")].dropna(subset=[PRIMARY])
    if fx.empty:
        lines.append("frontier：没有可选的 fixed 晚期误差数据，跳过 s*。")
        return None
    s_star = float(fx.sort_values([PRIMARY, "eta_scale"]).iloc[0].eta_scale)
    rows = []
    for _, p in pts.iterrows():
        fp = fx[(fx["probe_rmse_early"] <= p["probe_rmse_early"] + 1e-12)
                & (fx[PRIMARY] <= p[PRIMARY] + 1e-12)
                & ((fx["probe_rmse_early"] < p["probe_rmse_early"] - 1e-12)
                   | (fx[PRIMARY] < p[PRIMARY] - 1e-12))]
        rows.append({**p.to_dict(), "dominated_by_some_fixed": bool(len(fp)),
                     "dominating_fixed_scales": ",".join(fmt_scale(z) for z in fp.eta_scale)})
    pd.DataFrame(rows).to_csv(od / "frontier_pareto.csv", index=False, encoding="utf-8-sig")
    lines.append("== frontier：固定学习率扫描（探索性，不作为独立显著性检验）==\n"
                 + pd.DataFrame(rows).round(3).to_string(index=False))
    lines.append(f"fixed 晚期 RMSE 最小候选 s*={fmt_scale(s_star)}；"
                 f"后续单个尺度实验：--scales {fmt_scale(s_star)}。"
                 "Pareto 为样本均值的描述性判定，不是统计显著性。")
    grid = sorted(fx.eta_scale.unique())
    if s_star in (grid[0], grid[-1]):
        lines.append("注意：fixed 最小值落在扫描边界，若要称为最优学习率，应继续扩展档位。")
    return s_star


def pinoise_analysis(df, od, lines):
    """加性和乘性 PI 噪声：同一果蝇的 DA_k10−fixed 斜率，预设两项 Holm 校正。"""
    import pandas as pd
    from hdx.stats import describe_diff, holm, per_unit_slope
    if PRIMARY not in df or not df[PRIMARY].notna().any():
        lines.append("pinoise：没有 ≥120 秒的晚期 RMSE，跳过噪声斜率检验。")
        return
    per_fly = df.groupby(["eta_scale", "noise", "rule", "fly"])[PRIMARY].mean().reset_index()
    raw, infer = [], []
    single_scale = per_fly.eta_scale.nunique() == 1
    for scale, part in per_fly.groupby("eta_scale"):
        pivot = part.pivot_table(index=["fly", "noise"], columns="rule", values=PRIMARY)
        if not {"DA_k10", "fixed"} <= set(pivot.columns):
            continue
        dd = (pivot["DA_k10"] - pivot["fixed"]).dropna().rename("delta").reset_index()
        for kind in ("add", "mul", "gain"):
            lv = dd[dd.noise.eq("clean") | dd.noise.str.startswith(kind)].copy()
            if lv.noise.nunique() < 2:
                continue
            def normalized_level(x):
                if x == "clean":
                    return 0.0
                if kind == "gain":
                    return (1.0 - float(x[4:])) / PINOISE_MAX[kind]
                return float(x[len(kind):]) / PINOISE_MAX[kind]
            lv["level"] = lv.noise.map(normalized_level)
            slopes = per_unit_slope(lv, "fly", "level", "delta")
            obj = {"eta_scale": scale, "noise_type": kind,
                   "slope_desc": "Δ(DA_k10−fixed) 每个预设最大噪声强度的变化",
                   **describe_diff(slopes)}
            raw.append(obj)
            if kind in PINOISE_FAMILY:
                needed = PINOISE_REQUIRED[kind]
                per_fly_levels = dd[dd.noise.isin(needed)].groupby("fly").noise.nunique()
                complete = (needed <= set(dd.noise.unique())
                            and len(per_fly_levels) >= MIN_INDEPENDENT_UNITS
                            and per_fly_levels.eq(len(needed)).all())
                infer.append({**obj, "direction": PINOISE_FAMILY[kind],
                              "all_levels_present": bool(complete),
                              "family_complete": False, "holm_p_t": float("nan"),
                              "meets_decision_rule": False})
        for nz, dz in dd.groupby("noise"):
            raw.append({"eta_scale": scale, "noise_type": nz,
                        "slope_desc": "本噪声条件的 Δ(DA_k10−fixed)",
                        **describe_diff(dz.delta.to_numpy())})
    sl = pd.DataFrame(raw)
    sl.to_csv(od / "noise_slopes.csv", index=False, encoding="utf-8-sig")
    infer_df = pd.DataFrame(infer)
    if len(infer_df):
        eligible = (single_scale and len(infer_df) == len(PINOISE_FAMILY)
                    and set(infer_df.noise_type) == set(PINOISE_FAMILY)
                    and infer_df.all_levels_present.all()
                    and infer_df.p_t.notna().all() and infer_df.p_wilcoxon.notna().all())
        if eligible:
            infer_df["holm_p_t"] = holm(infer_df.p_t.to_numpy())
            infer_df["family_complete"] = True
            infer_df["meets_decision_rule"] = [
                bool(r.holm_p_t < 0.05 and r.p_wilcoxon < 0.05
                     and _supports_direction(r.to_dict(), r.direction))
                for _, r in infer_df.iterrows()
            ]
        infer_df.to_csv(od / "noise_slope_tests.csv", index=False, encoding="utf-8-sig")
        lines.append("== pinoise 两项预设斜率：add<0, mul>0；双侧 t 的 Holm p；"
                     "斜率按各噪声类预设最高强度归一化 ==\n"
                     + infer_df.round(4).to_string(index=False))
        if not eligible:
            lines.append("pinoise 检验族尚不完整或同时使用了多个学习率尺度：只报告探索性斜率。")
    elif len(sl):
        lines.append("== 参考可靠性探索性统计 ==\n" + sl.round(4).to_string(index=False))


def cmd_analyze(args):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    import pandas as pd

    from hdx.signals import parse_rule
    od = out_dir(args)
    df = collect(od)
    if df.empty:
        print("没有结果")
        return
    probe_cols = sorted([c for c in df.columns if c.startswith("probe_rmse_t")], key=lambda c: int(c[12:]))
    metrics = [PRIMARY, "probe_rmse_mean", "probe_rmse_early", "probe_auc", "formation_time_s", "formation_hit",
               *probe_cols, "rmse_free_final", "map_resid_sd_deg", "map_consistency", "track_rmse",
               "upd_total", "upd_frac_fast", "upd_frac_slow", "update_R_cv",
               "eta_peak_over_mean", "eta_speed_corr", "alloc_l1_relative_error", "alloc_capped_frac"]
    # 20 秒的 --quick 没有 ≥120 秒的晚期 RMSE；此时生成诊断表而不做确认性检验。
    metrics = [m for m in metrics if m in df.columns and df[m].notna().any()]
    if PRIMARY not in metrics:
        print("提示：本次数据没有 120 秒以后的冻结探针，跳过晚期主指标和正式判定。")
    keys = ["fly", "start_s", "eta_scale", "noise"]
    df = add_shift_means(df, keys, metrics)
    lines, con_all = [], []
    groups = df.groupby(["eta_scale", "noise"])
    means = df.groupby(["eta_scale", "noise", "rule", "fly"])[metrics].mean().groupby(
        ["eta_scale", "noise", "rule"]).mean()
    means.round(3).to_csv(od / "rule_means.csv", encoding="utf-8-sig")
    headline = [m for m in [PRIMARY, "probe_rmse_early", "probe_auc", "formation_time_s",
                           "rmse_free_final", "upd_frac_fast", "upd_frac_slow"] if m in means]
    lines.append("== 各条件均值（先在果蝇内平均形成期，再平均果蝇）==\n"
                 + means[headline].round(2).to_string())
    if args.suite == "alloc" and "alloc_l1_relative_error" in df:
        check = df[df.rule.str.startswith("alloc_")].groupby("rule")[
            ["alloc_l1_relative_error", "alloc_capped_frac"]].agg(["mean", "max"])
        check.round(5).to_csv(od / "alloc_matching.csv", encoding="utf-8-sig")
        lines.append("== alloc 名义分配匹配检查（L1 相对误差 >1% 时不可声称已精确匹配）==\n"
                     + check.round(5).to_string())
    for (sc, nz), sub in groups:
        rules = sorted(sub.rule.unique())
        pairs = [(r, "fixed") for r in rules if r != "fixed"]
        for base in ("DA_k10", "vabs"):
            for ctrl in (f"{base}_shiftmean", f"{base}_s30", f"alloc_{base}"):
                if base in rules and ctrl in rules:
                    pairs.append((base, ctrl))
        for metric in (PRIMARY, "probe_rmse_early", "rmse_free_final"):
            if metric not in metrics:
                continue
            for o in contrasts_for(sub, metric, pairs):
                con_all.append({"eta_scale": sc, "noise": nz, **o})
    con = pd.DataFrame(con_all)
    fam = FAMILIES.get(args.suite, [])
    s_star = frontier_analysis(df, means, od, lines) if args.suite == "frontier" else None
    if fam and len(con):
        if df.eta_scale.nunique() != 1 or df.noise.nunique() != 1:
            lines.append("确认性检验需要事先固定单个 eta_scale 和 clean 条件；目前只报告探索性比较。")
        else:
            con = apply_holm(con, fam, PRIMARY)
    if len(con):
        con.round(5).to_csv(od / "contrasts.csv", index=False, encoding="utf-8-sig")
        show = con[con.metric == PRIMARY]
        cols = [c for c in ["eta_scale", "noise", "contrast", "mean", "ci_low", "ci_high", "n_neg", "n_pos", "dz",
                            "p_t", "p_wilcoxon", "holm_p_t", "meets_decision_rule"] if c in show.columns]
        if len(show):
            lines.append(f"== 配对比较，主要指标 {PRIMARY}（b − a，负 = b 更好；n = 果蝇）==\n"
                         + show[cols].round(3).to_string())
        else:
            lines.append("短程/冒烟测试：尚无主指标的配对检验，正式结论不予判定。")
        if fam:
            lines.append(f"确认性检验族与预设方向：{fam}；判定规则：{DECISION}")
            if not bool(con.get("family_complete", pd.Series(dtype=bool)).any()):
                lines.append("当前确认性检验族不完整（例如短程 quick 或缺少规定的对照），不得判为阳性。")
    if args.suite == "pinoise" or df.noise.nunique() > 1:
        pinoise_analysis(df, od, lines)
    print("\n\n".join(lines))

# ---------------------------------------------------------------- 噪声档位标定
def job_noisecal(job, out_dir):
    from path_integration import trial
    from hdx.probes import local_gain
    cfg = PI.get(job["pi"], job["calib"])
    v_full = inputs.fly_velocity(job["fly"])
    win = int(round(20 / DT))
    s0 = inputs.window_starts(len(v_full), win, 4, skip_steps=int(5 / DT))[job["window"]]
    v = v_full[s0:s0 + win]
    vm, _ = motor_with_noise(v, cfg, {**job, "start_s": float(job["window"])}, inputs.FLIES.index(job["fly"]))
    bump, true, _ = trial(v, cfg, "uniform:0.25", 180.0, v_motor=vm)
    err = wrap_deg(bump - true)
    return {"rmse": float(np.sqrt(np.mean(err ** 2))), "local_gain": local_gain(bump, true),
            "abs_err_20s": float(abs(err[-1]))}


def cmd_noisecal(args):
    noises = args.noises or SUITES["pinoise"]["noises"]
    noises = [n for n in noises if not n.startswith("ref")]
    flies = args.flies[:2] if args.quick else args.flies
    nwin = 1 if args.quick else 4
    jobs = [dict(name=f"cal_{fly}_w{w}_{nz}", fly=fly, window=w, noise=nz, pi=args.pi, calib=args.calib,
                 pin_tau=args.pin_tau, **parse_noise(nz))
            for fly in flies for w in range(nwin) for nz in noises]
    od = DATA_DIR / "map_formation" / ("pinoise_quick" if args.quick else "pinoise")
    run_jobs(jobs, job_noisecal, od, args.workers)
    df = collect(od)
    tab = df.groupby("noise").agg(local_gain=("local_gain", "median"), rmse=("rmse", "median"),
                                  err20=("abs_err_20s", "median"), n=("rmse", "size"))
    tab = tab.loc[[n for n in noises if n in tab.index]]
    tab.round(2).to_csv(od / "noisecal_summary.csv", encoding="utf-8-sig")
    print("== 均匀权重、线索可见但无位置信息时，20 s 真实转动回放的路径积分误差（中位数）==\n" + tab.round(2).to_string())


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = ap.add_subparsers(dest="cmd", required=True)
    for name in ("run", "analyze", "noisecal"):
        p = sub.add_parser(name)
        p.add_argument("--suite", default="confirm", choices=list(SUITES))
        p.add_argument("--tag", default="")
        p.add_argument("--quick", action="store_true")
        p.add_argument("--workers", type=int, default=1)
        p.add_argument("--rules", nargs="+")
        p.add_argument("--scales", nargs="+", type=float)
        p.add_argument("--noises", nargs="+")
        p.add_argument("--starts", nargs="+", type=float)
        p.add_argument("--flies", nargs="+", default=inputs.FLIES)
        p.add_argument("--max-s", type=float, default=0.0)
        p.add_argument("--tile", type=int, default=0)
        p.add_argument("--probe-times", nargs="+", type=float)
        p.add_argument("--snap-s", type=float, default=10.0)
        p.add_argument("--formation-threshold", type=float, default=10.0,
                       help="探针 RMSE 首次达到的阈值（度）；用于形成时间诊断，不改变主指标")
        p.add_argument("--no-snaps", action="store_true", help="不保存权重快照（省空间；诊断脚本的捕获指标需要快照）")
        p.add_argument("--save-epg", action="store_true", help="仅用于 Fig. 1 单例轨迹：保存每10ms的全部 EPG 活动；不改动力学或统计")
        p.add_argument("--pi", default=PI.DEFAULT, choices=list(PI.VARIANTS))
        p.add_argument("--calib", default=CALIB)
        p.add_argument("--init", default="uniform", choices=["uniform", "random", "shuffled"])
        p.add_argument("--w0", type=float, default=0.25)
        p.add_argument("--schedule", default="light", choices=["light", "lightdark"])
        p.add_argument("--light-s", type=float, default=40.0)
        p.add_argument("--dark-s", type=float, default=20.0)
        p.add_argument("--pin-tau", type=float, default=0.5, help="路径积分噪声的相关时间 (s)")
    args = ap.parse_args()
    {"run": cmd_run, "analyze": cmd_analyze, "noisecal": cmd_noisecal}[args.cmd](args)


if __name__ == "__main__":
    main()

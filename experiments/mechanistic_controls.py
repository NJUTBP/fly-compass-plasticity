"""机制控制与稳健性实验的形成期模拟（朝向分配、学习目标替换、门控形状族、去尖峰、DA 参数敏感性与虚拟干预）。

job_supp 与 map_formation.job_form 的输入构造、预算匹配、网络调用、冻结探针和全部旧结果字段逐行相同
（tests/test_supp_job.py 在短程运行上逐字段核对）；只增加四个钩子：
  traj    轨迹预处理变体（A5：ds = 去尖峰、ds_clip450 …；orig = 原处理）
  rule    扩展门控（A1 apsi_* / apsiuni_* / shuf_*，A3 vpow* / vsat*，A6 DAk<k>_<参数><值>，A7 pause*/DA_k10_*）；
          旧规则名仍交给 signals.build_rate / map_formation.alloc_rate，数值不变
  target  可塑性后突触目标：bump（常规）| tf（教师强制，模板中心 = 真实朝向）| pf（相位强制）
  诊断    预算、分配、有效样本数、一阶驻留与 bump–地标分量（10 ms 与论文口径 50 ms）、带符号滞后、
          探针时刻的权重地图、模板所需的对齐 bump 剖面（只记录，不影响动力学）

子命令（在项目根目录运行；正式运行需 numba）：
  python experiments/mechanistic_controls.py env                       # 环境与代码指纹
  python experiments/mechanistic_controls.py diagnose --suite a1       # 不跑网络的门控诊断（预算、分配、驻留分量预测）
  python experiments/mechanistic_controls.py run --suite a1 --quick    # 冒烟（2 只果蝇 × 1 起点 × 20 s）
  python experiments/mechanistic_controls.py run --suite a1 --flies f06 f08 --tag pilot --workers 8
  python experiments/mechanistic_controls.py run --suite a1 --workers 16
  python experiments/mechanistic_controls.py template                  # 由 A1 的 Fixed 运行生成 TF/PF 模板（A2 之前）
  python experiments/mechanistic_controls.py run --suite a2tf --workers 16
  python experiments/mechanistic_controls.py status
结果：results/supp/<suite>[_<tag>][_quick]/（每个 run 一个 JSON + NPZ，可断点续跑）。
"""
import argparse
import json
import platform
import subprocess
import sys
from pathlib import Path

import _common
import numpy as np

import dwell_geometry as DG
import map_formation as P4
from hdx import DATA_DIR, inputs
from hdx import gates as G
from hdx import pi as PI
from hdx import template as TP
from hdx import trajectories as TR
from hdx.params import BIN, DT, P_NAMES
from hdx.probes import circ_mean_deg, frozen_probe, map_from_weights, probe_metrics, wrap_deg
from hdx.runner import collect, run_jobs
from hdx.signals import bin_means, build_rate, presyn_gate, speedup_needed
from hdx.sim import bump_init, cue_path, run
from hdx.weights import W_vis_init

ROOT = Path(__file__).resolve().parents[1]
OUT = DATA_DIR / "mechanistic_controls"
TEMPLATE = OUT / "templates" / "epg_bump_template.json"
SCALE = 0.037037                       # 与 confirm/alloc/kinetics 套件命令行 --scales 0.037037 相同
PRIMARY = P4.PRIMARY
TH = np.arange(1, 65) * 2 * np.pi / 64
LAG_EDGES = (0.0, 5.0, 10.0, 20.0, 40.0, 80.0, 160.0, np.inf)
UNMATCHED = ("const_low",)             # 以及名称以 u 结尾的 A7 规则（见 is_budget_matched）

COND = {
    "clean": dict(noise="clean", target="bump", traj="orig"),
    "tf": dict(noise="clean", target="tf", traj="orig", template_kind="vonmises"),
    "tfemp": dict(noise="clean", target="tf", traj="orig", template_kind="table"),
    "pf": dict(noise="clean", target="pf", traj="orig", template_kind="vonmises"),
    "ref4": dict(noise="ref4", target="bump", traj="orig"),
    "ds": dict(noise="clean", target="bump", traj="ds"),
    "dsclip450": dict(noise="clean", target="bump", traj="ds_clip450"),
    "dsclip300": dict(noise="clean", target="bump", traj="ds_clip300"),
}
LONG = dict(max_s=600.0, tile=2, probe_times=P4.PT_LONG)
SHORT = dict(max_s=300.0, tile=1, probe_times=P4.PT_SHORT)
A1_RULES = ["fixed", "DA_k10", "alloc_DA_k10", "vabs",
            "apsi_DA_k10_d1", "shuf_DA_k10",                                   # 确认族 (i)(ii)(iii)
            "apsiuni_d1", "shuf_vabs", "apsi_vabs_d1",                         # 探索
            "apsi_DA_k10_d0.5", "apsi_DA_k10_d2", "apsi_DA_k10_d5.625", "apsi_DA_k10_d11.25", "apsi_DA_k10_d22.5"]
A2_CORE = ["fixed", "DA_k10", "alloc_DA_k10", "vabs", "apsi_DA_k10_d1"]
A3_RULES = ["fixed", "vpow0.25", "vpow0.5", "vpow0.75", "vabs", "vpow1.5", "v2",
            "vsat5", "vsat10", "vsat20", "vsat40", "vsat80", "vsat160", "DA_k10"]
A5_RULES = ["fixed", "DA_k10", "DA_k10_s15", "DA_k10_s30", "DA_k10_s60", "DA_k10_s90", "vabs", "alloc_DA_k10"]
A6_RULES = (["fixed", "DA", "DA_k10"]
            + [f"DAk{k}_{p}{m:g}" for k in (1, 10) for p in ("Vmax", "lam", "beta", "z0") for m in (0.5, 1.5)]
            + [f"DAk{k}_Km{km:g}" for k in (1, 10) for km in (0.5, 1.0, 2.0, 3.0)])
A7_RULES = ["fixed", "DA_k10", "pause10", "move10", "move10_s2",
            "DA_k10_pp50m", "DA_k10_pp50u", "DA_k10_tp50u", "DA_k10_x1.5u"]
SUITES = {
    "a1": dict(rules=A1_RULES, conds=["clean"], save_profile=True, **LONG),
    "a2tf": dict(rules=A2_CORE, conds=["tf"], **LONG),
    "a2pf": dict(rules=["fixed", "DA_k10", "alloc_DA_k10"], conds=["pf"], **LONG),
    "a2ref": dict(rules=A2_CORE, conds=["ref4"], save_profile=True, **LONG),
    "a2tfemp": dict(rules=["fixed", "DA_k10"], conds=["tfemp"], **LONG),
    "a3": dict(rules=A3_RULES, conds=["clean"], **SHORT),
    "a5": dict(rules=A5_RULES, conds=["ds"], **LONG),
    "a5clip": dict(rules=["fixed", "DA_k10", "vabs"], conds=["dsclip450", "dsclip300"], **LONG),
    "a6": dict(rules=A6_RULES, conds=["clean"], **SHORT),
    "a7": dict(rules=A7_RULES, conds=["clean"], **LONG),
}


# ------------------------------------------------------------------ 代码与计划指纹
_PROV = {}


def provenance():
    return {}


# ------------------------------------------------------------------ 学习率
def is_budget_matched(rule):
    return not (rule in UNMATCHED or (G.classify(rule)[0] in ("daextra", "dascale") and rule.endswith("u")))


def make_rate(rule, X, job, fidx):
    """返回 (eta, info, local_gate)。旧规则与 job_form 完全同一调用；新规则见 hdx/gates.py。"""
    da, v, burn, pre, opp, mu = X["da"], X["v"], X["burn"], X["pre"], X["opp"], X["mu"]
    kind, par = G.classify(rule)
    if kind is None:
        if rule.startswith("alloc_"):
            return P4.alloc_rate(rule, da, v, burn, pre, opp)
        da_alt = {}
        key = speedup_needed(rule)
        if key is not None:
            cache = X.setdefault("_da_cache", {})          # 同一输入的同一函数调用，只为省时间，数值不变
            if key not in cache:
                cache[key] = inputs.dopamine(v, burn_in=burn, speedup=float(key)) / 2.1 * job["eta_scale"]
            da_alt[key] = cache[key]
        eta, info = build_rate(rule, da, v, opp, da_alt=da_alt, v_burn=burn)
        return eta, info, None
    info = {"rule": rule, "gate_kind": kind}
    h = G.step_heading_deg(mu, start_rad=np.pi)
    if kind in ("apsi", "shuf"):
        src_eta, _, src_lg = make_rate(par["src"], X, job, fidx)
        if src_lg is not None:
            raise ValueError(f"{rule}: 来源规则不能是通道分配规则")
        if kind == "apsi":
            eta, gi = G.heading_alloc_rate(src_eta, h, float(par["dpsi"]), da, opp, pre)
        else:
            ss, key = G.run_seed(fidx, job["start_s"], rule)
            eta, gi = G.cell_shuffle(src_eta, h, float(par.get("dpsi", 1.0)), float(par.get("win", 60.0)),
                                     np.random.default_rng(ss), da, opp, pre)
            gi["seed_key"] = json.dumps(key)
            gi["mix_frac"] = shuffle_mixing(src_eta, h, float(par.get("dpsi", 1.0)), float(par.get("win", 60.0)), v)
        gi["src_rule"] = par["src"]
        gi["corr_with_src_10ms"] = float(np.corrcoef(bin_means(eta), bin_means(src_eta))[0, 1])
        info.update(gi)
    elif kind == "apsiuni":
        eta, gi = G.heading_alloc_rate(np.ones(len(v)), h, float(par["dpsi"]), da, opp, pre, uniform=True)
        info.update(gi)
    elif kind in ("vpow", "vsat", "pause"):
        x = (G.vpow(v, float(par["alpha"])) if kind == "vpow" else
             G.vsat(v, float(par["vs"])) if kind == "vsat" else G.pause_gate(v, float(par["thr"])))
        eta, scale, berr = G.budget_match(x, da, opp)
        info.update(scale=scale, budget_rel_error=berr)
    elif kind == "dap":
        k = float(par["k"])
        pkey = G.DAP_KEY[par["par"]]
        val = float(par["val"]) if pkey == "Km" else float(par["val"]) * G.DA_DEFAULT[pkey]
        D = G.dopamine_param(v, burn_in=burn, speedup=k, **{pkey: val})
        eta, scale, berr = G.budget_match(D / 2.1 * job["eta_scale"], da, opp)
        info.update(scale=scale, budget_rel_error=berr, da_param=pkey, da_value=val, da_speedup=k,
                    tau_D_lowD_s=G.tau_D(k, **{pkey: val}))
    elif kind in ("daextra", "dascale"):
        base, _, _ = make_rate("DA_k10", X, job, fidx)
        if kind == "dascale":
            eta = base * float(par["f"])
            info.update(budget_factor=float(par["f"]))
        else:
            shape = G.pause_gate(v) if par["kind"] == "pp" else G.move_gate(v)
            tot, c = G.da_plus_extra(base, shape, int(par["pct"]) / 100.0, opp)
            if par["mode"] == "m":
                eta, scale, berr = G.budget_match(tot, da, opp)
                info.update(scale=scale, budget_rel_error=berr)
            else:
                eta = tot
            info.update(extra_coef=c, extra_frac=int(par["pct"]) / 100.0, extra_locked_to=par["kind"])
    else:
        raise ValueError(rule)
    return eta, info, None


def shuffle_mixing(src_eta, h, dpsi, win_s, v):
    """来源门控质量中、位于“同时含静止(<10°/s)与运动步”的格子里的比例：打乱能破坏对齐的上限。"""
    k, K = G.heading_bins(h, dpsi)
    cell = (np.arange(len(h), dtype=np.int64) // int(round(win_s / DT))) * K + k
    slow = np.abs(v) < 10.0
    nc = int(cell.max()) + 1
    has_slow = np.bincount(cell, weights=slow.astype(float), minlength=nc) > 0
    has_fast = np.bincount(cell, weights=(~slow).astype(float), minlength=nc) > 0
    mass = np.bincount(cell, weights=src_eta, minlength=nc)
    return float(mass[has_slow & has_fast].sum() / max(mass.sum(), 1e-300))


def target_kwargs(job, mu):
    tgt = job.get("target", "bump")
    if tgt == "bump":
        return {}, {"target": "bump"}
    tpl = TP.load_template(job["template"], job.get("template_kind", "vonmises"))
    kw = dict(tf_mode=1 if tgt == "tf" else 2, tf_kind=tpl["tf_kind"], tf_par=tpl["tf_par"], tf_tab=tpl["tf_tab"])
    if tgt == "tf":
        kw.update(tf_mu=mu, tf_mu0=np.pi)          # cue_path 的起点 π：第 0 步开始时的真实朝向
    return kw, {"target": tgt, "template_kind": tpl["kind"],
                "template_par": json.dumps([float(x) for x in tpl["par"]])}


# ------------------------------------------------------------------ 诊断（只读模拟输出）
def _chunked_record(eta10, pre, ang10, chunk=10000):
    n = min(len(eta10), len(pre), len(ang10))
    z = np.zeros(64, dtype=complex)
    for a in range(0, n, chunk):
        b = min(n, a + chunk)
        z += ((eta10[a:b, None] * pre[a:b]) * np.exp(1j * (ang10[a:b, None] - TH[None, :]))).sum(axis=0)
    return z


def _rms(x):
    return float(np.degrees(np.sqrt(np.nanmean(np.asarray(x) ** 2))))


def map_geometry(W, occ):
    r = DG.learned_residual(W)
    d = np.clip(0.8 - W, 0.0, None)
    depth = np.abs((np.exp(1j * TH)[:, None] * d).sum(axis=0))
    ok = depth > 1e-6 * max(depth.max(), 1e-300)
    return r, dict(weight_resid_rms_deg=_rms(r), occ_slope=DG.occ_weighted_slope(r, occ),
                   map_depth_cv=float(depth[ok].std() / max(depth[ok].mean(), 1e-300)) if ok.any() else np.nan)


def first_order_metrics(r_learn, eta10, pre, phase10, heading10, occ, suffix):
    bhat = DG.field_residual(_chunked_record(eta10, pre, phase10))
    btru = DG.field_residual(_chunked_record(eta10, pre, heading10))
    refp = wrap_deg(np.degrees(bhat - btru))
    return dict(**{f"firstorder_rms_deg{suffix}": _rms(bhat), f"dwell_rms_deg{suffix}": _rms(btru),
                   f"reference_part_rms_deg{suffix}": float(np.sqrt(np.nanmean(refp ** 2))),
                   f"corr_resid_firstorder{suffix}": DG.corr(r_learn, bhat),
                   f"corr_resid_dwell{suffix}": DG.corr(r_learn, btru),
                   f"rms_ratio_resid_dwell{suffix}": _rms(r_learn) / max(_rms(btru), 1e-12),
                   f"occ_slope_dwell{suffix}": DG.occ_weighted_slope(btru, occ),
                   f"occ_slope_firstorder{suffix}": DG.occ_weighted_slope(bhat, occ)}), bhat, btru


def lag_and_discrepancy(phase10, heading10, v10, eta10):
    n = min(len(phase10), len(heading10), len(v10), len(eta10))
    d = np.angle(np.exp(1j * (phase10[:n] - heading10[:n])))
    d = np.angle(np.exp(1j * (d - np.angle(np.mean(np.exp(1j * d))))))
    v, eta = v10[:n], eta10[:n]
    s = np.abs(v)
    out = {}
    for lab, m in (("slow", s < 10), ("mid", (s >= 10) & (s < 60)), ("fast", s >= 60)):
        out[f"discrepancy10_rms_{lab}_deg"] = _rms(d[m]) if m.any() else np.nan
    lag = -np.sign(v) * np.degrees(d)
    wl, ul, mass = [], [], []
    for lo, hi in zip(LAG_EDGES[:-1], LAG_EDGES[1:]):
        m = (s >= lo) & (s < hi) & (v != 0)
        ul.append(float(np.mean(lag[m])) if m.any() else np.nan)
        wl.append(float(np.sum(eta[m] * lag[m]) / np.sum(eta[m])) if m.any() and np.sum(eta[m]) > 0 else np.nan)
        mass.append(float(np.sum(eta[m]) / max(np.sum(eta), 1e-300)))
    out.update(lag_edges=list(LAG_EDGES[:-1]), lag_mean_deg=ul, lag_gate_weighted_deg=wl, lag_gate_mass_frac=mass,
               lag_gate_weighted_overall_deg=float(np.sum(eta * lag) / max(np.sum(eta), 1e-300)))
    return out


def profile_summary(E_rec, phase10, v10, t0_s=10.0, chunk=10000):
    k0 = int(round(t0_s / (BIN * DT)))
    E, ph = E_rec[k0:], phase10[k0:len(E_rec)]
    sums = np.zeros(TP.NBINS)
    cnt = np.zeros(TP.NBINS)
    if len(E) == 0:                      # 冒烟测试等短于 10 s 的运行
        nan = float("nan")
        return sums, cnt, dict(pv_mean_slow=nan, pv_mean_mid=nan, pv_mean_fast=nan, epg_peak_mean=nan,
                               epg_frac_samples_above_E0=nan)
    for a in range(0, len(E), chunk):
        s_, c_ = TP.aligned_profile_accumulate(E[a:a + chunk], ph[a:a + chunk])
        sums += s_
        cnt += c_
    pv = np.hypot(E @ np.cos(TH), E @ np.sin(TH))
    s = np.abs(v10[k0:k0 + len(E)])
    out = {f"pv_mean_{lab}": float(pv[m].mean()) if m.any() else np.nan
           for lab, m in (("slow", s < 10), ("mid", (s >= 10) & (s < 60)), ("fast", s >= 60))}
    out.update(epg_peak_mean=float(E.max(axis=1).mean()), epg_frac_samples_above_E0=float(np.mean(E.max(axis=1) > 0.85)))
    return sums, cnt, out


# ------------------------------------------------------------------ 单个任务
def job_supp(job, out_dir):
    fly = job["fly"]
    fidx = TR.fly_index(fly)                      # 原 8 只果蝇与 inputs.FLIES.index 相同
    cfg = PI.get(job["pi"], job["calib"] or None)
    assert float(cfg["prm"][P_NAMES.index("ref_amp")]) == 0.0, "冻结探针的参数必须关闭参考电流"
    v_full = TR.velocity_variant(fly, job.get("traj", "orig"))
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
    vis = P4.schedule(nb, job)
    pre = presyn_gate(_common.cue_activity(mu[_common.bin_end_index(T)], vis))
    opp = pre.sum(axis=1)
    labels = _common.speed_labels(v, (10, 60))
    rule = job["rule"]
    X = dict(v=v, burn=burn, da=da, mu=mu, pre=pre, opp=opp)
    eta, info, local_gate = make_rate(rule, X, job, fidx)
    if "mean_eta" not in info:
        info["mean_eta"], info["peak_eta"] = float(eta.mean()), float(eta.max())
    W0 = W_vis_init(job["init"], w0=job["w0"], seed=100 * fidx + int(job["start_s"]) % 97)
    prm = cfg["prm"].copy()
    v_motor, v_cmd = P4.motor_with_noise(v, cfg, job, fidx)
    ref_mu = None
    if job["ref_amp"] > 0:                       # 唯象参考：中心 = 真实朝向（+ 可选布朗漂移）
        rng = np.random.default_rng(1000 + 100 * fidx + int(job["start_s"]))
        step = np.sqrt(2 * job["ref_drift"] * DT * BIN) * rng.standard_normal(nb)
        ref_mu = mu + np.deg2rad(np.repeat(np.cumsum(step), BIN)[:T])
        prm[P_NAMES.index("ref_amp")] = job["ref_amp"]
    tfkw, tinfo = target_kwargs(job, mu)
    snap_every = int(round(job["snap_s"] / DT))
    record_E = bool(job.get("save_profile", False) or job.get("save_E", False))
    r = run(v, eta, WB0=W0, muB=mu, visB=vis, Wpen=cfg["Wpen"], motor=cfg["motor"], prm=prm,
            v_motor=v_motor, labels=labels, n_labels=3, snap_every=snap_every,
            E0=bump_init(center_rad=mu[0]), ref_mu=ref_mu, local_gate=local_gate,
            record_E=record_E, **tfkw)
    # ---------------- 以下至 row 结束与 job_form 相同（另记录各探针时刻的响应）
    snaps = r["snaps"]
    final = map_from_weights(r["WB"])
    tc = [map_from_weights(S) for S in snaps] + [final]
    cues_f, resp_f, _ = frozen_probe(r["WB"], Wpen=cfg["Wpen"], motor=cfg["motor"], prm=cfg["prm"])
    pm_final = probe_metrics(cues_f, resp_f)
    probes = {}
    probe_resp, probe_W = {}, {}
    for pt in job["probe_times"]:
        if pt >= T * DT - 1e-9:
            probes[int(round(T * DT))] = pm_final["rmse_free"]
            probe_resp[int(round(T * DT))] = resp_f
            probe_W[int(round(T * DT))] = r["WB"]
            continue
        k = min(int(round(pt / job["snap_s"])), len(snaps) - 1)
        cues, resp, _ = frozen_probe(snaps[k], Wpen=cfg["Wpen"], motor=cfg["motor"], prm=cfg["prm"])
        probes[int(round(k * job["snap_s"]))] = probe_metrics(cues, resp)["rmse_free"]
        probe_resp[int(round(k * job["snap_s"]))] = resp
        probe_W[int(round(k * job["snap_s"]))] = snaps[k]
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
    formation_time = float(reached[0]) if len(reached) else float("nan")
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
    # ---------------- 补充实验新增字段（不改上面任何一项）
    lg_row = None if local_gate is None else local_gate[0]
    opp_eff = opp if lg_row is None else (pre * lg_row[None, :]).sum(axis=1)
    ref = G.eq6_ref(da, opp)
    got = float(np.dot(eb, opp_eff))
    occ = pre.sum(axis=0) / pre.sum()
    phase10 = np.asarray(r["phase"], float)
    head10 = np.asarray(mu[steps - 1], float)
    pre_eff = pre if lg_row is None else pre * lg_row[None, :]
    r_learn, geo = map_geometry(r["WB"], occ)
    fo10, bhat, btru = first_order_metrics(r_learn, eb, pre, phase10, head10, occ, "")
    z50 = dict(phase=phase10[::5], heading=head10[::5], eta_10ms=eb, v_10ms=bin_means(v))
    bhat50, btru50 = DG.first_order_fields(z50, pre)
    extra_row = {
        "suite": job.get("suite"), "cond": job.get("cond"), "traj": job.get("traj", "orig"), **tinfo,
        "probe_times": [float(t) for t in job["probe_times"]],
        "budget_matched": is_budget_matched(rule), "eq6_budget_ref": ref,
        "eq6_budget_rel_dev": got / ref - 1.0 if ref > 0 else float("nan"),
        "n_eff_median": G.n_eff_channels(eta, pre_eff)[0], "gate_autocorr_s": G.autocorr_time(eb),
        **{f"nominal_frac_{k2}_eq6": v2 for k2, v2 in
           ((kk.replace("nominal_frac_", ""), vv) for kk, vv in G.speed_mass_fractions(eta, v, opp).items())},
        **geo, **fo10,
        "firstorder_rms_deg_50ms": _rms(bhat50), "dwell_rms_deg_50ms": _rms(btru50),
        "reference_part_rms_deg_50ms": _rms(np.angle(np.exp(1j * (bhat50 - btru50)))),
        "corr_resid_firstorder_50ms": DG.corr(r_learn, bhat50), "corr_resid_dwell_50ms": DG.corr(r_learn, btru50),
        "occ_slope_dwell_50ms": DG.occ_weighted_slope(btru50, occ),
        **DG.discrepancy_by_speed(z50),
        **lag_and_discrepancy(phase10, head10, bin_means(v), eb),
        **{f"gate_{k2}": v2 for k2, v2 in info.items()
           if k2 not in ("rule", "mean_eta", "peak_eta") and isinstance(v2, (int, float, str, bool))},
        **provenance()}
    for t, W in sorted(probe_W.items()):
        _, g2 = map_geometry(W, occ)
        extra_row[f"weight_resid_rms_t{t}"] = g2["weight_resid_rms_deg"]
        extra_row[f"occ_slope_t{t}"] = g2["occ_slope"]
    if job.get("traj", "orig") != "orig":
        rep = TR.variant_report(fly, job["traj"])
        extra_row.update({f"traj_{k2}": v2 for k2, v2 in rep.items() if k2 not in ("fly", "variant")})
    extra = {}
    if record_E and job.get("save_profile", False):
        sums, cnt, prof = profile_summary(r["E_rec"], phase10, bin_means(v))
        extra.update(profile_sums=sums, profile_cnt=cnt)
        extra_row.update(prof)
    if job.get("save_snaps", False):
        extra["snaps"] = snaps.astype(np.float32)
    if job["pin_add"] > 0 or job["pin_mul"] > 0 or job["pin_gain"] != 1.0:
        extra["vcmd_10ms"] = bin_means(v_cmd).astype(np.float32)
    if lg_row is not None:
        extra["local_gate"] = lg_row
    tt = sorted(probe_resp)
    np.savez_compressed(out_dir / f"{job['name']}.npz", W_final=r["WB"], upd_R=r["upd_R"],
                        probe_cues=cues_f, probe_resp=resp_f,
                        phase=r["phase"][::5].astype(np.float32), heading=mu[steps - 1][::5].astype(np.float32),
                        eta_10ms=eb.astype(np.float32), v_10ms=bin_means(v).astype(np.float32),
                        phase_10ms=phase10.astype(np.float32), heading_10ms=head10.astype(np.float32),
                        probe_times_saved=np.array(tt, float), probe_resp_all=np.array([probe_resp[t] for t in tt]),
                        W_at_probes=np.array([probe_W[t] for t in tt], dtype=np.float32),
                        resid_learned=r_learn, resid_dwell10=btru, resid_firstorder10=bhat,
                        resid_dwell50=btru50, resid_firstorder50=bhat50, occ=occ, **extra)
    return {**row, **extra_row}


# ------------------------------------------------------------------ 任务列表与运行
def make_jobs(suite, args):
    S = SUITES[suite]
    rules = args.rules or S["rules"]
    conds = args.conds or S["conds"]
    flies = args.flies
    starts = args.starts or P4.STARTS
    max_s, tile, probe_times, snap_s = S["max_s"], S["tile"], list(S["probe_times"]), 10.0
    if args.quick:
        flies, starts, max_s, tile, probe_times, snap_s = flies[:2], starts[:1], 20.0, 1, [10.0, 20.0], 5.0
    if getattr(args, "max_s", 0):
        max_s = args.max_s
    jobs = []
    for fly in flies:
        for start in starts:
            for cond in conds:
                c = COND[cond]
                for rule in rules:
                    job = dict(name=f"{fly}_s{int(start)}_{rule}_e{P4.fmt_scale(SCALE)}_{cond}", suite=suite,
                               cond=cond, fly=fly, start_s=float(start), rule=rule, eta_scale=SCALE,
                               noise=c["noise"], target=c["target"], traj=c["traj"],
                               template_kind=c.get("template_kind", ""), template=str(args.template),
                               pi="lin_x3_fast", calib=str(args.calib), init="uniform", w0=0.25, tile=tile,
                               max_s=max_s, schedule="light", light_s=40.0, dark_s=20.0, pin_tau=0.5,
                               snap_s=snap_s, probe_times=probe_times, save_snaps=False,
                               save_profile=bool(S.get("save_profile", False)), formation_threshold_deg=10.0,
                               **P4.parse_noise(c["noise"]))
                    jobs.append(job)
    return jobs


def suite_dir(suite, tag="", quick=False):
    return OUT / (suite + (f"_{tag}" if tag else "") + ("_quick" if quick else ""))


def _check_ready(args, jobs):
    calib = Path(args.calib)
    if not calib.is_absolute():
        calib = ROOT / calib
    if not calib.exists():
        raise SystemExit(f"缺少 PI 标定文件 {calib}")
    if any(j["target"] != "bump" for j in jobs):
        tp = Path(args.template)
        if not tp.exists():
            raise SystemExit(f"缺少 TF/PF 模板 {tp}：先完成 a1 套件，再运行 mechanistic_controls.py template")
    prov = provenance()


def cmd_run(args):
    jobs = make_jobs(args.suite, args)
    _check_ready(args, jobs)
    od = suite_dir(args.suite, args.tag, args.quick)
    print(f"套件 {args.suite} → {od}")
    failed = run_jobs(jobs, job_supp, od, args.workers)
    if failed:
        print(f"注意：{len(failed)} 个任务失败，对应 *.error.txt；修复前不要做正式分析。")


def cmd_status(args):
    for suite in SUITES:
        for d in sorted(OUT.glob(f"{suite}*")):
            # 只统计 <套件> 与 <套件>_<tag> 目录，避免前缀重合的子套件被误计入。
            if not d.is_dir() or not (d.name == suite or d.name.startswith(suite + "_")):
                continue
            n_json = len(list(d.glob("*.json")))
            n_err = len(list(d.glob("*.error.txt")))
            S = SUITES[suite]
            expect = len(S["rules"]) * len(S["conds"]) * 32
            print(f"{d.name:24s} 完成 {n_json:5d} / 预期 {expect:5d}（全量）  失败 {n_err}")


def cmd_env(_):
    prov = provenance()
    OUT.mkdir(parents=True, exist_ok=True)
    (OUT / "environment.json").write_text(json.dumps(prov, indent=1, ensure_ascii=False), encoding="utf-8")
    print(json.dumps(prov, indent=1, ensure_ascii=False))
    for s, S in SUITES.items():
        n = len(S["rules"]) * len(S["conds"]) * 32
        print(f"{s:8s} {len(S['rules']):2d} 规则 × {len(S['conds'])} 条件 × 32 = {n:4d} 个 {S['max_s']:.0f} s 运行")


# ------------------------------------------------------------------ 不跑网络的门控诊断
def cmd_diagnose(args):
    import pandas as pd
    jobs = make_jobs(args.suite, args)
    rows = []
    cache = {}
    for job in jobs:
        key = (job["fly"], job["start_s"], job["traj"], job["max_s"], job["tile"])
        if key not in cache:
            cache.clear()
            fly, fidx = job["fly"], TR.fly_index(job["fly"])
            v_full = TR.velocity_variant(fly, job["traj"])
            if job["tile"] > 1:
                v_full = np.tile(v_full, job["tile"])
            s0 = int(round(job["start_s"] / DT)) % len(v_full)
            v_roll = np.roll(v_full, -s0)
            T = min(len(v_full), int(round(job["max_s"] / DT)))
            v = np.ascontiguousarray(v_roll[:T])
            burn = np.ascontiguousarray(v_roll[-int(30 / DT):])
            da = inputs.dopamine(v, burn_in=burn) / 2.1 * job["eta_scale"]
            mu = cue_path(v)
            vis = P4.schedule(-(-T // BIN), job)
            pre = presyn_gate(_common.cue_activity(mu[_common.bin_end_index(T)], vis))
            X = dict(v=v, burn=burn, da=da, mu=mu, pre=pre, opp=pre.sum(axis=1))
            ref_eta, _, _ = make_rate("DA_k10", X, job, fidx)
            cache[key] = (X, ref_eta, fidx)
        X, ref_eta, fidx = cache[key]
        eta, info, lg = make_rate(job["rule"], X, job, fidx)
        pre_eff = X["pre"] if lg is None else X["pre"] * lg[0][None, :]
        h = G.step_heading_deg(X["mu"], np.pi)
        k1, K1 = G.heading_bins(h, 1.0)
        eb = bin_means(eta)
        T = len(X["v"])
        mu_b = X["mu"][_common.bin_end_index(T)]
        z = _chunked_record(eb, pre_eff, mu_b)
        btru = DG.field_residual(z)
        occ = X["pre"].sum(axis=0) / X["pre"].sum()
        got = float(np.dot(eb, pre_eff.sum(axis=1)))
        rows.append(dict(fly=job["fly"], start_s=job["start_s"], rule=job["rule"], cond=job["cond"],
                         budget_matched=is_budget_matched(job["rule"]),
                         eq6_budget_rel_dev=got / G.eq6_ref(X["da"], X["opp"]) - 1.0,
                         heading_alloc_l1_vs_DAk10_1deg=G.rel_l1(G.heading_mass(eta, k1, K1),
                                                                 G.heading_mass(ref_eta, k1, K1)),
                         channel_alloc_l1_vs_DAk10=G.rel_l1(G.channel_opportunity(eta, pre_eff),
                                                            G.channel_opportunity(ref_eta, X["pre"])),
                         corr_with_DAk10_10ms=float(np.corrcoef(eb, bin_means(ref_eta))[0, 1]) if eb.std() > 0 else np.nan,
                         corr_with_speed_10ms=(float(np.corrcoef(eb, bin_means(np.abs(X["v"])))[0, 1])
                                               if eb.std() > 0 else np.nan),
                         n_eff_median=G.n_eff_channels(eta, pre_eff)[0], gate_autocorr_s=G.autocorr_time(eb),
                         **G.speed_mass_fractions(eta, X["v"], X["opp"]),
                         dwell_rms_pred_deg=_rms(btru), occ_slope_dwell_pred=DG.occ_weighted_slope(btru, occ),
                         **{f"gate_{a}": b for a, b in info.items() if isinstance(b, (int, float, bool))}))
        print(f"{job['fly']} s{int(job['start_s'])} {job['rule']:22s} 预算偏差 {rows[-1]['eq6_budget_rel_dev']:+.1e}  "
              f"驻留 RMS 预测 {rows[-1]['dwell_rms_pred_deg']:.3f}°", flush=True)
    df = pd.DataFrame(rows)
    od = OUT / "diagnostics"
    od.mkdir(parents=True, exist_ok=True)
    tag = args.suite + (f"_{args.tag}" if args.tag else "") + ("_quick" if args.quick else "")
    df.to_csv(od / f"gates_{tag}.csv", index=False)
    fm = df.groupby(["rule", "fly"]).mean(numeric_only=True).groupby("rule").mean()
    fm.to_csv(od / f"gates_{tag}_rule_means.csv")
    cols = [c for c in ["eq6_budget_rel_dev", "heading_alloc_l1_vs_DAk10_1deg", "channel_alloc_l1_vs_DAk10",
                        "corr_with_DAk10_10ms", "corr_with_speed_10ms", "nominal_frac_slow", "n_eff_median",
                        "dwell_rms_pred_deg", "occ_slope_dwell_pred", "gate_mix_frac"] if c in fm.columns]
    print(fm[cols].round(4).to_string())
    bad = df[df.budget_matched & (df.eq6_budget_rel_dev.abs() > 1e-9)]
    if len(bad):
        print(f"错误：{len(bad)} 个预算匹配规则的 Eq. (6) 偏差 > 1e-9，停止正式运行并检查。")


# ------------------------------------------------------------------ 模板
def cmd_template(args):
    src = Path(args.source)
    files = sorted(src.glob(f"*_{args.rule}_e{P4.fmt_scale(SCALE)}_clean.npz"))
    if not files:
        raise SystemExit(f"{src} 中没有 {args.rule} 的 A1 运行结果（需要 save_profile）")
    if len(files) < 32 and not args.allow_partial:
        raise SystemExit(f"只有 {len(files)} 个运行（预设 32 个）；确有需要请加 --allow-partial（模板会标为临时）")
    sums = np.zeros(TP.NBINS)
    cnt = np.zeros(TP.NBINS)
    for f in files:
        z = np.load(f)
        if "profile_sums" not in z.files:
            raise SystemExit(f"{f.name} 没有对齐剖面（不是 a1 套件的 save_profile 输出）")
        sums += z["profile_sums"]
        cnt += z["profile_cnt"]
    tpl = TP.build_template(sums, cnt, sources=[f.name for f in files],
                            note=("PROVISIONAL (partial)" if len(files) < 32 else "locked source: a1 fixed, t>=10 s"))
    out = Path(args.template)
    if out.exists() and not args.overwrite:
        raise SystemExit(f"{out} 已存在；模板一旦用于 TF/PF 运行就不应改写（需要时加 --overwrite 并重跑 TF/PF）")
    TP.save_template(tpl, out)
    f = tpl["fit"]
    print(f"模板 {out}，{len(files)} 个运行，{tpl['n_samples']:.3g} 个样本")
    print(f"von Mises: b0={f['b0']:.4f}, a={f['a']:.4f}, κ={f['kappa']:.3f}; R²={f['r2']:.6f}; "
          f"最大偏差 {f['max_abs_dev']:.4f}; 一阶谐波 数据/拟合 {f['harmonic1_data']:.4f}/{f['harmonic1_fit']:.4f}; "
          f"峰值 数据/拟合 {f['peak_data']:.3f}/{f['peak_fit']:.3f}（E0 = 0.85）")


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = ap.add_subparsers(dest="cmd", required=True)
    for name in ("run", "diagnose"):
        p = sub.add_parser(name)
        p.add_argument("--suite", required=True, choices=list(SUITES))
        p.add_argument("--rules", nargs="+")
        p.add_argument("--conds", nargs="+", choices=list(COND))
        p.add_argument("--flies", nargs="+", default=inputs.FLIES)
        p.add_argument("--starts", nargs="+", type=float)
        p.add_argument("--tag", default="")
        p.add_argument("--quick", action="store_true")
        p.add_argument("--max-s", type=float, default=0.0)
        p.add_argument("--workers", type=int, default=1)
        p.add_argument("--calib", default=str(ROOT / P4.CALIB))
        p.add_argument("--template", default=str(TEMPLATE))
        p.add_argument("--allow-unlocked", action="store_true")
    t = sub.add_parser("template")
    t.add_argument("--source", default=str(suite_dir("a1")))
    t.add_argument("--rule", default="fixed")
    t.add_argument("--template", default=str(TEMPLATE))
    t.add_argument("--allow-partial", action="store_true")
    t.add_argument("--overwrite", action="store_true")
    sub.add_parser("status")
    sub.add_parser("env")
    args = ap.parse_args()
    {"run": cmd_run, "diagnose": cmd_diagnose, "template": cmd_template, "status": cmd_status,
     "env": cmd_env}[args.cmd](args)


if __name__ == "__main__":
    main()

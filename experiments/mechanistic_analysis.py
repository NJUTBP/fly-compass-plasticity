"""机制控制与稳健性实验的统计分析（只读 data/mechanistic_controls/ 下的运行结果，不运行模拟）。

  python experiments/mechanistic_analysis.py a1  [--tag pilot]
  python experiments/mechanistic_analysis.py a2
  python experiments/mechanistic_analysis.py a3 | a5 | a6 | a7
输出：data/mechanistic_controls/<实验>[_<tag>]/ 下的 CSV。
统计单位一律为果蝇（每只果蝇 4 个起点先平均）；确认性检验族沿用论文判定规则：
双侧配对 t 检验的 Holm p < 0.05、双侧 Wilcoxon p < 0.05、且 ≥ 7/8 只果蝇方向一致（map_formation.apply_holm）。
"""
import argparse
import io
import json
import zipfile
from pathlib import Path

import _common  # noqa: F401
import numpy as np
import pandas as pd

import map_formation as P4
import mechanistic_controls as SF
from hdx import gates as G
from hdx import inputs
from hdx import stats_ext as SX
from hdx import trajectories as TR
from hdx.runner import collect
from hdx.stats import describe_diff, paired

PRIMARY = P4.PRIMARY
ROOT = SF.ROOT
OUTA = SF.OUT
METRICS = [PRIMARY, "probe_rmse_early", "rmse_free_final", "formation_time_s", "formation_hit", "probe_auc",
           "probe_rmse_t10", "probe_rmse_t30", "probe_rmse_t60", "probe_rmse_t120", "probe_rmse_t300",
           "probe_rmse_t600", "track_rmse", "upd_total", "upd_frac_slow", "upd_frac_mid", "upd_frac_fast",
           "update_R_cv", "nominal_frac_slow", "nominal_frac_slow_eq6", "eta_speed_corr", "n_eff_median",
           "gate_autocorr_s", "weight_resid_rms_deg", "occ_slope", "map_depth_cv", "dwell_rms_deg",
           "firstorder_rms_deg", "reference_part_rms_deg", "corr_resid_dwell", "corr_resid_firstorder",
           "rms_ratio_resid_dwell", "occ_slope_dwell", "occ_slope_firstorder", "dwell_rms_deg_50ms",
           "reference_part_rms_deg_50ms", "occ_slope_dwell_50ms", "discrepancy_rms_slow_deg",
           "discrepancy_rms_mid_deg", "discrepancy_rms_fast_deg", "discrepancy10_rms_slow_deg",
           "discrepancy10_rms_mid_deg", "discrepancy10_rms_fast_deg", "lag_gate_weighted_overall_deg",
           "weight_resid_rms_t120", "weight_resid_rms_t300", "weight_resid_rms_t600", "occ_slope_t120",
           "occ_slope_t300", "occ_slope_t600", "pv_mean_slow", "pv_mean_mid", "pv_mean_fast", "epg_peak_mean",
           "eq6_budget_rel_dev", "gate_channel_alloc_l1_vs_src", "gate_corr_with_src_10ms", "gate_mix_frac",
           "gate_tau_D_lowD_s"]


# ------------------------------------------------------------------ 通用
def load(suite, tag="", required=True):
    d = SF.suite_dir(suite, tag)
    df = collect(d) if d.exists() else pd.DataFrame()
    if df.empty and required:
        raise SystemExit(f"{d} 没有结果：先运行 python experiments/mechanistic_controls.py run --suite {suite}")
    errs = sorted(d.glob("*.error.txt")) if d.exists() else []
    if errs:
        print(f"警告：{d.name} 有 {len(errs)} 个失败任务（*.error.txt），对应条件不完整。")
    return df


EXP_DIR = {
    "a1": "heading_allocation",
    "a2": "target_manipulation",
    "a3": "gate_shapes",
    "a5": "spike_controls",
    "a6": "da_sensitivity",
    "a7": "virtual_interventions",
}


def outdir(name, tag=""):
    base = EXP_DIR.get(name, name)
    d = OUTA / (base + (f"_{tag}" if tag else ""))
    d.mkdir(parents=True, exist_ok=True)
    return d


def fly_table(df, by=("cond", "rule")):
    m = [c for c in METRICS if c in df.columns]
    num = df[list(by) + ["fly"] + m].copy()
    for c in m:
        num[c] = pd.to_numeric(num[c], errors="coerce")
    return num.groupby(list(by) + ["fly"])[m].mean().reset_index()


def sel(ft, **kw):
    m = np.ones(len(ft), dtype=bool)
    for k, v in kw.items():
        m &= ft[k].eq(v).to_numpy()
    return ft[m].set_index("fly")


def diff(ft, metric, a, b):
    """b − a（果蝇层面）；a、b 为 dict(cond=…, rule=…)。返回 (差值数组, 果蝇列表)。"""
    A, B = sel(ft, **a)[metric], sel(ft, **b)[metric]
    j = A.index.intersection(B.index)
    d = (B[j] - A[j]).astype(float)
    return d.to_numpy(), list(j)


def row(name, d, metric=PRIMARY, **extra):
    return {"contrast": name, "metric": metric, **describe_diff(d), **extra}


def completeness(df, rules, conds, n_expected=32):
    out = []
    for c in conds:
        for r in rules:
            sub = df[(df["cond"] == c) & (df["rule"] == r)] if "cond" in df else df[df["rule"] == r]
            out.append(dict(cond=c, rule=r, n_runs=len(sub), n_flies=sub["fly"].nunique() if len(sub) else 0,
                            complete=bool(len(sub) == n_expected)))
    return pd.DataFrame(out)


def provenance_check(df):
    keys = ["code_sha256", "plan_sha256", "plan_locked", "git_commit", "numpy", "numba", "template_sha256"]
    out = {}
    for k in keys:
        if k in df.columns:
            vals = df[k].dropna().astype(str).unique().tolist()
            out[k] = vals
    return out


def write(od, name, obj):
    if isinstance(obj, pd.DataFrame):
        obj.to_csv(od / name, index=False, encoding="utf-8-sig")
    else:
        (od / name).write_text(obj, encoding="utf-8")


def classify_contrast(fam_row, tost):
    """单个对比的状态：差异（DAk10 更好 / 对照更好）、等效、二者兼有（显著但在 ±δ 内）或不确定。"""
    sig = bool(fam_row.get("meets_decision_rule", False))
    eq = bool(tost.get("equivalent", False))
    m = float(fam_row["mean"])
    if sig and eq:
        return "significant_within_bound"
    if sig:
        return "different_DAk10_better" if m < 0 else "different_control_better"
    if eq:
        return "equivalent"
    return "inconclusive"


# ------------------------------------------------------------------ A1
A1_FAMILY = {"DA_k10 − apsi_DA_k10_d1": "two-sided", "apsi_DA_k10_d1 − alloc_DA_k10": "two-sided",
             "DA_k10 − shuf_DA_k10": "two-sided"}
DPSI = [0.5, 1.0, 2.0, 5.625, 11.25, 22.5]


def cmd_a1(a):
    df = load("a1", a.tag)
    od = outdir("a1", a.tag)
    ft = fly_table(df)
    write(od, "fly_level.csv", ft)
    lines = [f"A1 结果目录 {SF.suite_dir('a1', a.tag)}；运行数 {len(df)}"]
    # 1) 诊断：预算、分配、打乱
    dcols = [c for c in ["eq6_budget_rel_dev", "gate_budget_rel_error", "gate_heading_alloc_shape_l1_vs_src",
                         "gate_channel_alloc_l1_vs_src", "gate_capped_bins_frac", "gate_n_bins_zeroed",
                         "gate_zeroed_src_mass_frac", "gate_cell_sum_max_rel_dev", "gate_values_multiset_equal",
                         "gate_mix_frac", "gate_corr_with_src_10ms", "nominal_frac_slow_eq6", "eta_speed_corr",
                         "n_eff_median", "upd_frac_slow", "upd_total"] if c in df.columns]
    diag = df.groupby("rule")[dcols].agg(lambda s: pd.to_numeric(s, errors="coerce").abs().max()
                                         if s.name in ("eq6_budget_rel_dev", "gate_budget_rel_error",
                                                       "gate_cell_sum_max_rel_dev") else
                                         pd.to_numeric(s, errors="coerce").mean())
    write(od, "a1_diagnostics.csv", diag.reset_index())
    invalid = []
    for rule in df.rule.unique():
        sub = df[df.rule == rule]
        if SF.is_budget_matched(rule) and pd.to_numeric(sub["eq6_budget_rel_dev"]).abs().max() > 1e-9:
            invalid.append(f"{rule}: Eq.(6) 偏差 > 1e-9")
        if rule.startswith("shuf_") and not sub["gate_values_multiset_equal"].astype(bool).all():
            invalid.append(f"{rule}: 打乱未保留取值多重集")
        if rule.startswith("apsi_") and "gate_heading_alloc_shape_l1_vs_src" in sub:
            lim = 2 * (pd.to_numeric(sub["gate_zeroed_src_mass_frac"]) + pd.to_numeric(sub["gate_capped_src_mass_frac"])) + 1e-9
            if (pd.to_numeric(sub["gate_heading_alloc_shape_l1_vs_src"]) > lim).any():
                invalid.append(f"{rule}: 朝向分配误差超出截断/置零可解释的范围")
    lines.append("== 有效性检查 ==\n" + ("全部通过" if not invalid else "\n".join(invalid)))
    # 2) 预设检验族（细粒度分配族）
    rows = []
    for name in A1_FAMILY:
        b, a_ = [s.strip() for s in name.split("−")]
        d, _ = diff(ft, PRIMARY, dict(cond="clean", rule=a_), dict(cond="clean", rule=b))
        rows.append(row(name, d))
    con = P4.apply_holm(pd.DataFrame(rows), A1_FAMILY, PRIMARY)
    tost = {}
    for name in ("DA_k10 − apsi_DA_k10_d1", "DA_k10 − shuf_DA_k10"):
        b, a_ = [s.strip() for s in name.split("−")]
        d, _ = diff(ft, PRIMARY, dict(cond="clean", rule=a_), dict(cond="clean", rule=b))
        tost[name] = SX.tost_paired(d, SX.TOST_DELTA_DEG)
    con["tost_p"] = con.contrast.map(lambda c: tost.get(c, {}).get("tost_p", np.nan))
    con["ci90_low"] = con.contrast.map(lambda c: tost.get(c, {}).get("ci90_low", np.nan))
    con["ci90_high"] = con.contrast.map(lambda c: tost.get(c, {}).get("ci90_high", np.nan))
    con["min_equivalence_bound"] = con.contrast.map(lambda c: tost.get(c, {}).get("min_equivalence_bound", np.nan))
    con["status"] = [classify_contrast(r, tost.get(r["contrast"], {})) if r["contrast"] in tost else
                     ("different" if r["meets_decision_rule"] else "not_established") for _, r in con.iterrows()]
    write(od, "family.csv", con)
    # 3) 预设检验族判定
    st = dict(zip(con.contrast, con.status))
    mean = dict(zip(con.contrast, con["mean"]))
    met = dict(zip(con.contrast, con.meets_decision_rule))
    s_i, s_iii = st.get("DA_k10 − apsi_DA_k10_d1"), st.get("DA_k10 − shuf_DA_k10")
    labels = []
    if s_i in ("equivalent", "significant_within_bound") and s_iii in ("equivalent", "significant_within_bound"):
        labels.append("情形 1（细粒度朝向分配足以解释）")
    if s_i == "different_DAk10_better" and s_iii == "different_DAk10_better":
        labels.append("情形 2（细粒度分配之外，时序仍然重要）")
    if s_i == "different_DAk10_better" and met.get("apsi_DA_k10_d1 − alloc_DA_k10") and \
            mean.get("apsi_DA_k10_d1 − alloc_DA_k10", 0) < 0:
        labels.append("情形 3（部分解释：Alloc-ψ 优于 Alloc，但不及 DAk10）")
    if not labels:
        labels.append("未达任何预设情形：如实报告为不确定/混合结果，仅给出估计值与区间")
    if not con.family_complete.any():
        labels = ["检验族不完整（缺条件或 n < 8），不作判定"]
    # 4) 可解释比例
    fr = []
    for x in ["alloc_DA_k10", "apsi_DA_k10_d1", "shuf_DA_k10"] + [f"apsi_DA_k10_d{d:g}" for d in DPSI if d != 1.0]:
        num, _ = diff(ft, PRIMARY, dict(cond="clean", rule=x), dict(cond="clean", rule="fixed"))
        den, _ = diff(ft, PRIMARY, dict(cond="clean", rule="DA_k10"), dict(cond="clean", rule="fixed"))
        if len(num) and len(den) == len(num):
            fr.append(dict(control=x, **SX.ratio_of_means(num, den)))
    fr = pd.DataFrame(fr)
    write(od, "explained_fraction.csv", fr)
    # 5) 分辨率扫描（探索）
    res = []
    for dp in DPSI:
        rname = f"apsi_DA_k10_d{dp:g}"
        s = sel(ft, cond="clean", rule=rname)
        if s.empty:
            continue
        d_da, _ = diff(ft, PRIMARY, dict(cond="clean", rule="DA_k10"), dict(cond="clean", rule=rname))
        d_al, _ = diff(ft, PRIMARY, dict(cond="clean", rule="alloc_DA_k10"), dict(cond="clean", rule=rname))
        lo, hi = SX.boot_mean_ci(s[PRIMARY].to_numpy())
        res.append(dict(dpsi_deg=dp, rule=rname, late_rmse=float(s[PRIMARY].mean()), ci_low=lo, ci_high=hi,
                        minus_DAk10=float(np.mean(d_da)), minus_DAk10_ci=str(SX.boot_mean_ci(d_da)),
                        minus_Alloc=float(np.mean(d_al)), minus_Alloc_ci=str(SX.boot_mean_ci(d_al)),
                        **{c: float(s[c].mean()) for c in ("gate_channel_alloc_l1_vs_src", "gate_corr_with_src_10ms",
                                                           "dwell_rms_deg", "reference_part_rms_deg", "occ_slope",
                                                           "nominal_frac_slow_eq6", "upd_frac_slow") if c in s}))
    res = pd.DataFrame(res)
    write(od, "resolution_scan.csv", res)
    # 6) 其他探索性对比
    ex = []
    pairs = [("apsi_DA_k10_d1", "shuf_DA_k10"), ("apsiuni_d1", "fixed"), ("apsiuni_d1", "alloc_DA_k10"),
             ("apsiuni_d1", "DA_k10"), ("vabs", "shuf_vabs"), ("vabs", "apsi_vabs_d1"), ("apsi_vabs_d1", "fixed"),
             ("shuf_DA_k10", "fixed"), ("apsi_DA_k10_d1", "fixed"), ("DA_k10", "fixed"), ("alloc_DA_k10", "fixed"),
             ("DA_k10", "alloc_DA_k10")]
    for b, a_ in pairs:
        for m in (PRIMARY, "probe_rmse_early", "rmse_free_final", "formation_time_s", "occ_slope", "dwell_rms_deg",
                  "reference_part_rms_deg", "upd_frac_slow", "n_eff_median"):
            if m in ft:
                d, _ = diff(ft, m, dict(cond="clean", rule=a_), dict(cond="clean", rule=b))
                if len(d) >= 3:
                    ex.append(row(f"{b} − {a_}", d, metric=m))
    write(od, "a1_exploratory_contrasts.csv", pd.DataFrame(ex))
    means = ft.groupby("rule").mean(numeric_only=True)
    write(od, "a1_rule_means.csv", means.reset_index())
    show = [c for c in (PRIMARY, "probe_rmse_early", "formation_time_s", "occ_slope", "dwell_rms_deg",
                        "reference_part_rms_deg", "nominal_frac_slow_eq6", "upd_frac_slow", "n_eff_median") if c in means]
    lines.append("== 规则均值（果蝇内先平均）==\n" + means[show].round(3).to_string())
    lines.append("== 预设检验族（细粒度分配族；Holm；判定规则同论文；TOST δ = ±0.5°）==\n" + con[
        ["contrast", "n", "mean", "ci_low", "ci_high", "n_neg", "n_pos", "p_t", "p_wilcoxon", "holm_p_t",
         "meets_decision_rule", "tost_p", "ci90_low", "ci90_high", "min_equivalence_bound", "status"]
    ].round(4).to_string(index=False))
    lines.append("== 结局判定 ==\n" + "；".join(labels))
    if len(fr):
        lines.append("== 可解释比例 (Fixed − X)/(Fixed − DAk10) ==\n" + fr.round(3).to_string(index=False))
    if len(res):
        lines.append("== 分辨率扫描（探索性）==\n" + res.round(3).to_string(index=False))
    write(od, "summary.txt", "\n\n".join(lines))
    print("\n\n".join(lines))


# ------------------------------------------------------------------ A2
def _rc(df):
    df = df.copy()
    df["cond"] = df["cond"].astype(str)
    return df


def cmd_a2(a):
    parts = [load("a1", a.tag)]
    for s in ("a2tf", "a2pf", "a2ref", "a2tfemp"):
        x = load(s, a.tag, required=(s == "a2tf"))
        if not x.empty:
            parts.append(x)
    df = _rc(pd.concat([p.dropna(axis=1, how="all") for p in parts if not p.empty], ignore_index=True))
    df = df[df.rule.isin(SF.A2_CORE)]
    od = outdir("a2", a.tag)
    ft = fly_table(df)
    write(od, "fly_level.csv", ft)
    lines = [f"A2：条件 {sorted(df.cond.unique())}；指纹 {json.dumps(provenance_check(df))}"]
    # 实现校验（不是证据）：TF 下学到的残差 ≈ 驻留分量
    tf = df[df.cond == "tf"]
    if len(tf):
        c = pd.to_numeric(tf["corr_resid_dwell"])
        rr = pd.to_numeric(tf["rms_ratio_resid_dwell"])
        ok = (c > 0.95) & (rr >= 0.9) & (rr <= 1.1)
        lines.append(f"== TF 实现校验（预设：相关 > 0.95 且 RMS 比 0.9–1.1；属数学后果的检验，不是机制证据）==\n"
                     f"通过 {int(ok.sum())}/{len(tf)} 个运行；相关中位数 {c.median():.4f}，RMS 比中位数 {rr.median():.3f}；"
                     f"模板 SHA {tf['template_sha256'].unique().tolist()}")
        sl = ft[ft.cond == "tf"].groupby("rule")[["occ_slope", "occ_slope_dwell"]].mean()
        lines.append("TF 下的权重地图斜率与仅驻留预测（Fixed、Alloc 预期接近 0.965）：\n" + sl.round(4).to_string())
    # 预设 A2 族：(a) TF 下 DAk10 − Fixed；(b) 交互 I
    fam = {"tf: DA_k10 − fixed": "two-sided", "interaction (DA_k10 − fixed)_regular − (DA_k10 − fixed)_TF": "two-sided"}
    rows, d_reg, d_tf = [], None, None
    if {"clean", "tf"} <= set(ft.cond):
        d_tf, f1 = diff(ft, PRIMARY, dict(cond="tf", rule="fixed"), dict(cond="tf", rule="DA_k10"))
        d_reg, f2 = diff(ft, PRIMARY, dict(cond="clean", rule="fixed"), dict(cond="clean", rule="DA_k10"))
        common = sorted(set(f1) & set(f2))
        s_tf = pd.Series(d_tf, index=f1)[common].to_numpy()
        s_reg = pd.Series(d_reg, index=f2)[common].to_numpy()
        rows.append(row("tf: DA_k10 − fixed", s_tf))
        rows.append(row("interaction (DA_k10 − fixed)_regular − (DA_k10 − fixed)_TF", s_reg - s_tf))
        con = P4.apply_holm(pd.DataFrame(rows), fam, PRIMARY)
        write(od, "family.csv", con)
        lines.append("== 预设 A2 族（Holm；双侧）==\n" + con[["contrast", "n", "mean", "ci_low", "ci_high", "n_neg",
                                                         "n_pos", "p_t", "p_wilcoxon", "holm_p_t",
                                                         "meets_decision_rule"]].round(4).to_string(index=False))
        share = SX.ratio_of_means(s_tf, s_reg)
        lines.append(f"采样可解释占比 S = (DAk10 − Fixed)_TF / (DAk10 − Fixed)_常规 = {share['estimate']:.3f} "
                     f"[{share['ci_low']:.3f}, {share['ci_high']:.3f}]（加性假设下的统计分摊，不是因果分解；"
                     f"分母 bootstrap 变号比例 {share['den_sign_flip_frac']:.3f}）")
    # 各规则在各条件下相对 Fixed 的优势、条件间交互（探索）
    ex = []
    conds = [c for c in ("clean", "pf", "tf", "tfemp", "ref4") if c in set(ft.cond)]
    for rule in SF.A2_CORE[1:]:
        for c in conds:
            d, _ = diff(ft, PRIMARY, dict(cond=c, rule="fixed"), dict(cond=c, rule=rule))
            if len(d) >= 3:
                ex.append(row(f"{c}: {rule} − fixed", d))
        for c1, c2 in (("clean", "tf"), ("clean", "pf"), ("pf", "tf"), ("clean", "ref4"), ("tf", "tfemp")):
            if c1 in conds and c2 in conds:
                d1, g1 = diff(ft, PRIMARY, dict(cond=c1, rule="fixed"), dict(cond=c1, rule=rule))
                d2, g2 = diff(ft, PRIMARY, dict(cond=c2, rule="fixed"), dict(cond=c2, rule=rule))
                cm = sorted(set(g1) & set(g2))
                if len(cm) >= 3:
                    x1 = pd.Series(d1, index=g1)[cm].to_numpy()
                    x2 = pd.Series(d2, index=g2)[cm].to_numpy()
                    ex.append(row(f"interaction {rule}: ({c1}) − ({c2})", x1 - x2,
                                  share_c2_over_c1=SX.ratio_of_means(x2, x1)["estimate"]))
    for rule in SF.A2_CORE:
        for c1, c2 in (("clean", "pf"), ("pf", "tf"), ("clean", "tf"), ("clean", "ref4")):
            if c1 in conds and c2 in conds:
                d, _ = diff(ft, PRIMARY, dict(cond=c1, rule=rule), dict(cond=c2, rule=rule))
                if len(d) >= 3:
                    ex.append(row(f"{rule}: {c2} − {c1}", d))
    for c in conds:
        d, _ = diff(ft, PRIMARY, dict(cond=c, rule="apsi_DA_k10_d1"), dict(cond=c, rule="DA_k10"))
        if len(d) >= 3:
            ex.append(row(f"{c}: DA_k10 − apsi_DA_k10_d1（与 A1 互证）", d))
    write(od, "a2_exploratory_contrasts.csv", pd.DataFrame(ex))
    # 跨 run 回归：晚期探针 RMSE ~ 权重残差 RMS；最终探针 ~ 最终权重残差
    reg = []
    dd = df.copy()
    wcols = [c for c in ("weight_resid_rms_t120", "weight_resid_rms_t300", "weight_resid_rms_t600") if c in dd]
    dd["weight_resid_rms_late"] = dd[wcols].apply(pd.to_numeric, errors="coerce").mean(axis=1)
    for c in conds + ["all"]:
        sub = dd if c == "all" else dd[dd.cond == c]
        if len(sub) < 6:
            continue
        for y, x in ((PRIMARY, "weight_resid_rms_late"), ("rmse_free_final", "weight_resid_rms_deg")):
            reg.append(dict(cond=c, y=y, x=x, **SX.cluster_boot_slope(pd.to_numeric(sub[x]), pd.to_numeric(sub[y]),
                                                                       sub["fly"])))
    reg = pd.DataFrame(reg)
    write(od, "a2_regression.csv", reg)
    # 用驻留分量之差预测 TF 下的优势（探索）
    if "tf" in conds and len(reg):
        rt = reg[(reg.cond == "tf") & (reg.y == "rmse_free_final")]
        if len(rt):
            b = float(rt.slope.iloc[0])
            dw, g = diff(ft, "dwell_rms_deg", dict(cond="tf", rule="fixed"), dict(cond="tf", rule="DA_k10"))
            obs, g2 = diff(ft, "rmse_free_final", dict(cond="tf", rule="fixed"), dict(cond="tf", rule="DA_k10"))
            lines.append(f"== 用驻留分量之差预测 TF 下的最终探针优势（探索）==\n斜率 {b:.3f}；预测 {b * np.mean(dw):+.3f}°，"
                         f"实测 {np.mean(obs):+.3f}° {SX.boot_mean_ci(obs)}")
    means = ft.groupby(["cond", "rule"]).mean(numeric_only=True)
    write(od, "a2_cond_rule_means.csv", means.reset_index())
    show = [c for c in (PRIMARY, "rmse_free_final", "weight_resid_rms_deg", "dwell_rms_deg", "reference_part_rms_deg",
                        "occ_slope", "occ_slope_dwell", "track_rmse") if c in means]
    lines.append("== 条件 × 规则均值 ==\n" + means[show].round(3).to_string())
    if len(reg):
        lines.append("== 回归（以果蝇为簇的 bootstrap CI）==\n" + reg.round(4).to_string(index=False))
    write(od, "summary.txt", "\n\n".join(lines))
    print("\n\n".join(lines))


# ------------------------------------------------------------------ A3
ALPHA = {"fixed": 0.0, "vpow0.25": 0.25, "vpow0.5": 0.5, "vpow0.75": 0.75, "vabs": 1.0, "vpow1.5": 1.5, "v2": 2.0}
VS = {f"vsat{v}": float(v) for v in (5, 10, 20, 40, 80, 160)}


def _argmin_interior(ft, mapping, n_boot=SX.N_BOOT, seed=SX.BOOT_SEED):
    piv = pd.DataFrame({r: sel(ft, cond="clean", rule=r)[PRIMARY] for r in mapping}).dropna()
    xs = np.array([mapping[r] for r in piv.columns])
    order = np.argsort(xs)
    M = piv.to_numpy()[:, order]
    xs = xs[order]
    am = int(np.argmin(M.mean(axis=0)))
    rng = np.random.default_rng(seed)
    idx = rng.integers(0, len(M), (n_boot, len(M)))
    bam = np.argmin(M[idx].mean(axis=1), axis=1)
    return dict(argmin=float(xs[am]), interior=bool(0 < am < len(xs) - 1),
                p_boot_interior=float(np.mean((bam > 0) & (bam < len(xs) - 1))), n_flies=len(M))


def cmd_a3(a):
    df = load("a3", a.tag)
    od = outdir("a3", a.tag)
    ft = fly_table(df)
    write(od, "fly_level.csv", ft)
    rows = []
    for fam, mp in (("alpha", ALPHA), ("v_s", VS)):
        for r, x in mp.items():
            s = sel(ft, cond="clean", rule=r)
            if s.empty:
                continue
            d, _ = diff(ft, PRIMARY, dict(cond="clean", rule="fixed"), dict(cond="clean", rule=r))
            lo, hi = SX.boot_mean_ci(s[PRIMARY].to_numpy())
            lag = df[df.rule == r]["lag_gate_weighted_deg"].dropna()
            lagm = np.nanmean(np.array(lag.tolist(), dtype=float), axis=0) if len(lag) else []
            rows.append(dict(family=fam, rule=r, x=x, late_rmse=float(s[PRIMARY].mean()), ci_low=lo, ci_high=hi,
                             minus_fixed=float(np.mean(d)) if len(d) else np.nan,
                             minus_fixed_ci=str(SX.boot_mean_ci(d)) if len(d) else "",
                             **{c: float(s[c].mean()) for c in ("n_eff_median", "lag_gate_weighted_overall_deg",
                                                                "dwell_rms_deg", "reference_part_rms_deg",
                                                                "upd_frac_slow", "nominal_frac_slow_eq6",
                                                                "eta_speed_corr", "gate_autocorr_s") if c in s},
                             lag_by_speed_gate_weighted=json.dumps([round(float(v), 4) for v in lagm])))
    tab = pd.DataFrame(rows)
    write(od, "curves.csv", tab)
    opt = pd.DataFrame([dict(family="alpha", **_argmin_interior(ft, ALPHA)), dict(family="v_s", **_argmin_interior(ft, VS))])
    write(od, "a3_optimum.csv", opt)
    v_all = np.concatenate([np.abs(TR.raw_velocity_deg(f)) for f in inputs.FLIES])
    aeff = G.powerlaw_fit_Dss(np.clip(v_all, 0, 600), lo=10.0)
    lines = ["A3（探索性；不进入 Holm 族）",
             "== 曲线 ==\n" + tab.drop(columns=["lag_by_speed_gate_weighted"]).round(3).to_string(index=False),
             "== 内部最优（网格固定；bootstrap 下最优点落在内部的比例）==\n" + opt.round(3).to_string(index=False),
             f"== D_ss(|v|) 在运动样本（|v| ≥ 10 °/s，至 99% 分位数）上的等效幂律 ==\nα_eff = {aeff[0]:.3f}，"
             f"范围 {aeff[2]}，R² = {aeff[3]:.3f}",
             "注：内部最优是待检验的预测而非理论必然；若不存在，按网格如实报告，不调整参数范围。"]
    write(od, "summary.txt", "\n\n".join(lines))
    print("\n\n".join(lines))


# ------------------------------------------------------------------ A5
def _orig_rows(dirs):
    parts = []
    for d in dirs:
        d = Path(d)
        if not d.is_absolute():
            d = ROOT / d
        if d.exists():
            x = collect(d)
            if len(x):
                x = x.copy()
                x["cond"] = x["cond"] if "cond" in x else "clean"
                x["source_dir"] = d.name
                parts.append(x)
    if not parts:
        return pd.DataFrame()
    x = pd.concat(parts, ignore_index=True)
    x = x[(x["noise"] == "clean") & (np.abs(pd.to_numeric(x["eta_scale"]) - SF.SCALE) < 1e-6)]
    x = x[(x["cond"].astype(str) == "clean") & (pd.to_numeric(x["duration_s"]) > 599)]
    return x.drop_duplicates(subset=["fly", "start_s", "rule"], keep="first")


def cmd_a5(a):
    ds = load("a5", a.tag)
    clip = load("a5clip", a.tag, required=False)
    orig = _orig_rows(a.orig_dirs)
    od = outdir("a5", a.tag)
    lines = ["A5 速度尖峰稳健性"]
    spikes = pd.DataFrame(TR.current_fly_table())
    reps = pd.DataFrame([TR.variant_report(f, v) for f in inputs.FLIES for v in ("ds", "ds_clip450", "ds_clip300")])
    write(od, "a5_spike_report.csv", spikes)
    write(od, "a5_variant_report.csv", reps)
    lines.append("== 每只果蝇的替换采样==\n" + spikes[
        ["fly", "n_spikes", "max_abs_raw", "frac_above_300", "stationary_frac"]
    ].round(4).to_string(index=False))
    metrics = [PRIMARY]
    dsx = P4.add_shift_means(ds, ["fly", "start_s", "eta_scale", "noise"], metrics)
    con_all = []
    for fam_name, fam in (("confirm", P4.FAMILIES["confirm"]), ("alloc", P4.FAMILIES["alloc"])):
        rows = []
        for name in fam:
            b, a_ = [s.strip() for s in name.split("−")]
            o = paired(dsx, "fly", "rule", PRIMARY, a_, b)
            if o:
                rows.append(o)
        if rows:
            con = P4.apply_holm(pd.DataFrame(rows), fam, PRIMARY)
            con["family_name"] = fam_name
            con_all.append(con)
    if con_all:
        con = pd.concat(con_all, ignore_index=True)
        write(od, "families_despiked.csv", con)
        lines.append("== 去尖峰轨迹上重跑的两个原检验族 ==\n" + con[
            ["family_name", "contrast", "n", "mean", "ci_low", "ci_high", "n_neg", "n_pos", "holm_p_t", "p_wilcoxon",
             "meets_decision_rule"]].round(4).to_string(index=False))
    if len(orig):
        both = pd.concat([ds.dropna(axis=1, how="all").assign(cond="ds"), orig.dropna(axis=1, how="all").assign(cond="clean")], ignore_index=True)
        ft = fly_table(both)
        ex = []
        for rule in SF.A5_RULES:
            d, _ = diff(ft, PRIMARY, dict(cond="clean", rule=rule), dict(cond="ds", rule=rule))
            if len(d) >= 3:
                ex.append(row(f"{rule}: despiked − original", d))
        for rule in ("DA_k10", "vabs", "alloc_DA_k10"):
            d1, g1 = diff(ft, PRIMARY, dict(cond="clean", rule="fixed"), dict(cond="clean", rule=rule))
            d2, g2 = diff(ft, PRIMARY, dict(cond="ds", rule="fixed"), dict(cond="ds", rule=rule))
            cm = sorted(set(g1) & set(g2))
            if len(cm) >= 3:
                ex.append(row(f"({rule} − fixed)_despiked − (…)_original", pd.Series(d2, index=g2)[cm].to_numpy()
                              - pd.Series(d1, index=g1)[cm].to_numpy()))
        write(od, "a5_vs_original.csv", pd.DataFrame(ex))
        lines.append("== 与原轨迹的配对比较（原结果来自 " + ", ".join(sorted(orig.source_dir.unique())) + "）==\n"
                     + pd.DataFrame(ex)[["contrast", "n", "mean", "ci_low", "ci_high", "n_neg", "n_pos"]].round(4)
                     .to_string(index=False))
    else:
        lines.append("没有找到原轨迹的对照结果（--orig-dirs）；只报告去尖峰条件内的检验族。")
    if len(clip):
        both = pd.concat([ds, clip], ignore_index=True)
        ft = fly_table(both)
        ex = []
        for c in ("ds", "dsclip450", "dsclip300"):
            for rule in ("DA_k10", "vabs"):
                d, _ = diff(ft, PRIMARY, dict(cond=c, rule="fixed"), dict(cond=c, rule=rule))
                if len(d) >= 3:
                    ex.append(row(f"{c}: {rule} − fixed", d))
        write(od, "clip_sensitivity.csv", pd.DataFrame(ex))
        lines.append("== 限幅敏感性 ==\n" + pd.DataFrame(ex)[["contrast", "n", "mean", "ci_low", "ci_high", "n_neg",
                                                         "n_pos"]].round(4).to_string(index=False))
    write(od, "summary.txt", "\n\n".join(lines))
    print("\n\n".join(lines))


# ------------------------------------------------------------------ A6
def cmd_a6(a):
    df = load("a6", a.tag)
    od = outdir("a6", a.tag)
    ft = fly_table(df)
    rows = []
    for rule in SF.A6_RULES:
        s = sel(ft, cond="clean", rule=rule)
        if s.empty:
            continue
        kind, par = G.classify(rule)
        if rule == "DA":
            k, tau, src = 1.0, G.tau_D(1.0), "default"
        elif rule == "DA_k10":
            k, tau, src = 10.0, G.tau_D(10.0), "default"
        elif kind == "dap":
            k, tau = float(par["k"]), float(s["gate_tau_D_lowD_s"].mean())
            src = "Km：文献值 1.3 μM 附近的扫描" if par["par"] == "Km" else "唯象参数 ±50%"
        else:
            k, tau, src = np.nan, np.nan, "reference"
        ref = "DA_k10" if k == 10 else ("DA" if k == 1 else None)
        d_f, _ = diff(ft, PRIMARY, dict(cond="clean", rule="fixed"), dict(cond="clean", rule=rule))
        d_r, _ = (diff(ft, PRIMARY, dict(cond="clean", rule=ref), dict(cond="clean", rule=rule))
                  if ref and rule != ref else (np.array([]), []))
        rows.append(dict(rule=rule, speedup=k, tau_D_lowD_s=tau, provenance=src, late_rmse=float(s[PRIMARY].mean()),
                         minus_fixed=float(np.mean(d_f)) if len(d_f) else np.nan,
                         minus_fixed_ci=str(SX.boot_mean_ci(d_f)) if len(d_f) else "",
                         minus_default=float(np.mean(d_r)) if len(d_r) else np.nan,
                         minus_default_ci=str(SX.boot_mean_ci(d_r)) if len(d_r) else "",
                         eta_speed_corr=float(s["eta_speed_corr"].mean()),
                         gate_autocorr_s=float(s["gate_autocorr_s"].mean()) if "gate_autocorr_s" in s else np.nan))
    tab = pd.DataFrame(rows)
    write(od, "sensitivity.csv", tab)
    g = tab[tab.rule != "fixed"]
    s1 = SX.spearman_exact(g.tau_D_lowD_s, g.late_rmse, max_exact=0, n_mc=20000)
    s2 = SX.spearman_exact(g.eta_speed_corr, g.late_rmse, max_exact=0, n_mc=20000)
    lines = ["A6 多巴胺样门控参数敏感性（探索性；全部按 Eq. 6 匹配到默认慢速 DA 的共同预算）",
             tab.round(4).to_string(index=False),
             f"跨变体（描述性，变体并非独立样本）：晚期 RMSE ~ τ_D Spearman ρ = {s1['rho']:.3f}；"
             f"~ 与 |v| 的相关 ρ = {s2['rho']:.3f}"]
    write(od, "summary.txt", "\n\n".join(lines))
    print("\n\n".join(lines))


# ------------------------------------------------------------------ A7
def _offsets(npz, t):
    z = np.load(npz)
    tt = list(z["probe_times_saved"])
    if t not in tt:
        return None
    resp = np.asarray(z["probe_resp_all"][tt.index(t)], float)
    cues = np.asarray(z["probe_cues"], float)
    d = np.radians(((resp - cues) + 180) % 360 - 180)
    return np.degrees(np.angle(np.exp(1j * (d - np.angle(np.mean(np.exp(1j * d)))))))


def detectability(df, d_dir, rules, t=300.0, sigmas=(10.0, 20.0), n_rep=3, ns=(4, 6, 8, 12, 16, 24, 32, 48),
                  n_sim=2000, seed=SX.BOOT_SEED):
    from scipy import stats as sps
    off = {}
    for _, r in df[df.rule.isin(rules)].iterrows():
        f = Path(d_dir) / f"{r['name']}.npz"
        o = _offsets(f, t) if f.exists() else None
        if o is not None:
            off.setdefault(r["rule"], {}).setdefault(r["fly"], []).append(o)
    rng = np.random.default_rng(seed)
    out = []
    flies = sorted(set.intersection(*[set(off.get(r, {})) for r in rules])) if all(r in off for r in rules) else []
    if not flies:
        return pd.DataFrame()

    def stat(o, s):
        x = o + rng.normal(0, s / np.sqrt(n_rep), o.shape)
        x = x - np.degrees(np.angle(np.mean(np.exp(1j * np.radians(x)), axis=-1, keepdims=True)))
        return np.sqrt(np.mean(x ** 2, axis=-1))

    a, b = rules
    for s in sigmas:
        for n in ns:
            pp = pu = 0
            for _ in range(n_sim):
                fl = rng.choice(flies, n)
                oa = np.array([off[a][f][rng.integers(len(off[a][f]))] for f in fl])
                ob = np.array([off[b][f][rng.integers(len(off[b][f]))] for f in fl])
                xa, xb = stat(oa, s), stat(ob, s)
                pp += sps.ttest_rel(xa, xb).pvalue < 0.05
                fl2 = rng.choice(flies, n)
                ob2 = np.array([off[b][f][rng.integers(len(off[b][f]))] for f in fl2])
                pu += sps.ttest_ind(xa, stat(ob2, s), equal_var=False).pvalue < 0.05
            out.append(dict(contrast=f"{b} vs {a}", probe_time_s=t, sigma_obs_deg=s, n_rep=n_rep, n_flies=n,
                            power_paired=pp / n_sim, power_unpaired=pu / n_sim))
    return pd.DataFrame(out)


def cmd_a7(a):
    df = load("a7", a.tag)
    od = outdir("a7", a.tag)
    ft = fly_table(df)
    ex = []
    for b, a_ in (("pause10", "fixed"), ("move10", "fixed"), ("pause10", "move10"), ("move10_s2", "move10"),
                  ("DA_k10_pp50m", "DA_k10"), ("DA_k10_pp50u", "DA_k10_x1.5u"), ("DA_k10_tp50u", "DA_k10_x1.5u"),
                  ("DA_k10_pp50u", "DA_k10_tp50u"), ("DA_k10_x1.5u", "DA_k10")):
        for m in (PRIMARY, "formation_time_s", "probe_rmse_t300"):
            if m in ft:
                d, _ = diff(ft, m, dict(cond="clean", rule=a_), dict(cond="clean", rule=b))
                if len(d) >= 3:
                    ex.append(row(f"{b} − {a_}", d, metric=m))
    ex = pd.DataFrame(ex)
    write(od, "contrasts.csv", ex)
    piv = pd.DataFrame({r: sel(ft, cond="clean", rule=r)[PRIMARY] for r in ("move10", "fixed", "pause10")}).dropna()
    n_order = int(((piv.move10 < piv.fixed) & (piv.fixed < piv.pause10)).sum())
    det = []
    for pair in (("fixed", "pause10"), ("fixed", "move10"), ("DA_k10_x1.5u", "DA_k10_pp50u")):
        x = detectability(df, SF.suite_dir("a7", a.tag), pair)
        if len(x):
            det.append(x)
    det = pd.concat(det, ignore_index=True) if det else pd.DataFrame()
    write(od, "detectability.csv", det)
    lines = ["A7 虚拟光遗传（探索性）",
             f"预测排序 仅转弯 < Fixed < 仅停顿：{n_order}/{len(piv)} 只果蝇完全符合",
             ex[ex.metric == PRIMARY][["contrast", "n", "mean", "ci_low", "ci_high", "n_neg", "n_pos"]].round(3)
             .to_string(index=False)]
    if len(det):
        lines.append("== 可检测性（300 s 探针偏移 + 观测噪声；功效来自对 8 条轨迹的重抽样，仅供实验设计参考）==\n"
                     + det.round(3).to_string(index=False))
    write(od, "summary.txt", "\n\n".join(lines))
    print("\n\n".join(lines))


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("experiment", choices=["a1", "a2", "a3", "a5", "a6", "a7"])
    ap.add_argument("--tag", default="")
    ap.add_argument("--orig-dirs", nargs="+", default=["data/mechanistic_controls/a1", "data/map_formation/confirm", "data/map_formation/alloc"])
    a = ap.parse_args()
    {"a1": cmd_a1, "a2": cmd_a2, "a3": cmd_a3, "a5": cmd_a5, "a6": cmd_a6, "a7": cmd_a7}[a.experiment](a)


if __name__ == "__main__":
    main()

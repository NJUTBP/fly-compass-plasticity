"""轨迹样本输入统计与跨个体剂量–反应分析（Supplementary Fig. 4A–B, Supplementary Table 4）。

  python experiments/trajectory_stats.py inventory
  python experiments/trajectory_stats.py doseresp [--runs data/mechanistic_controls/a1]
"""
import argparse
from pathlib import Path

import _common  # noqa: F401
import pandas as pd

import mechanistic_controls as MC
from hdx import stats_ext as SX
from hdx import trajectories as TR
from hdx.runner import collect

OD = MC.OUT / "trajectory_stats"


def cmd_inventory(_):
    OD.mkdir(parents=True, exist_ok=True)
    df = pd.DataFrame(TR.current_fly_table())
    df.to_csv(OD / "fly_inputs.csv", index=False)
    print(df.round(4).to_string(index=False))
    print(f"\n独立轨迹记录 n = {len(df)}；静止占比（|v| < 10 °/s，50 ms）范围 "
          f"{df.stationary_frac.min():.2f}–{df.stationary_frac.max():.2f}。")


def cmd_doseresp(a):
    OD.mkdir(parents=True, exist_ok=True)
    inp = pd.DataFrame(TR.current_fly_table()).set_index("fly")
    runs = Path(a.runs)
    df = collect(runs) if runs.exists() else pd.DataFrame()
    if df.empty:
        fly_csv = MC.OUT / "heading_allocation" / "fly_level.csv"
        if fly_csv.exists():
            df = pd.read_csv(fly_csv)
    if df.empty:
        raise SystemExit(f"{runs} 没有运行结果")
    sub = df[(df.cond == "clean") & df.rule.isin(["fixed", "DA_k10"])]
    piv = sub.groupby(["fly", "rule"])[MC.PRIMARY].mean().unstack("rule")
    adv = (piv["fixed"] - piv["DA_k10"]).rename("advantage_fixed_minus_DAk10")
    tab = inp[["stationary_frac", "occ_nonuniformity", "occ_kl_uniform", "mean_abs_speed", "duration_s"]].join(adv).dropna()
    tab.to_csv(OD / "doseresp_table.csv")
    rows = []
    for xcol in ("stationary_frac", "occ_nonuniformity", "occ_kl_uniform"):
        sp = SX.spearman_exact(tab[xcol], tab["advantage_fixed_minus_DAk10"])
        sl = SX.cluster_boot_slope(tab[xcol], tab["advantage_fixed_minus_DAk10"], tab.index)
        rows.append(dict(predictor=xcol, spearman_rho=sp["rho"], spearman_p_exact=sp["p_exact"],
                         spearman_n=sp["n"], spearman_method=sp["method"],
                         slope=sl["slope"], slope_ci_low=sl["ci_low"], slope_ci_high=sl["ci_high"]))
    out = pd.DataFrame(rows)
    out.to_csv(OD / "doseresp_tests.csv", index=False)
    print(tab.round(4).to_string())
    print("\n" + out.round(4).to_string(index=False))


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = ap.add_subparsers(dest="cmd", required=True)
    sub.add_parser("inventory")
    d = sub.add_parser("doseresp")
    d.add_argument("--runs", default=str(MC.suite_dir("a1")))
    args = ap.parse_args()
    {"inventory": cmd_inventory, "doseresp": cmd_doseresp}[args.cmd](args)


if __name__ == "__main__":
    main()

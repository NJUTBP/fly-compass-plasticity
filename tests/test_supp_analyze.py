"""supp_analyze 各分支的流程测试：在临时目录中写入“合成”的逐 run 结果（随机数，不是实验结果），
检查每个分析命令能完整运行、检验族完整、判定逻辑按预设工作。运行：python tests/test_supp_analyze.py
"""
import json
import sys
import tempfile
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "experiments"))

import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

import mechanistic_analysis as SA  # noqa: E402
import mechanistic_controls as SF  # noqa: E402
from hdx import inputs  # noqa: E402

PR = SA.PRIMARY


def _fake_rows(suite, cond, rules, effect, rng, out, duration=600.0, npz=False):
    d = out / suite
    d.mkdir(parents=True, exist_ok=True)
    fly_off = {f: rng.normal(0, 0.8) for f in inputs.FLIES}
    for f in inputs.FLIES:
        for st in (0.0, 150.0, 300.0, 450.0):
            for rule in rules:
                name = f"{f}_s{int(st)}_{rule}_e0.03704_{cond}"
                late = 6.5 + fly_off[f] + effect.get(rule, 0.0) + rng.normal(0, 0.15)
                row = dict(name=name, suite=suite, cond=cond, fly=f, start_s=st, rule=rule, eta_scale=SF.SCALE,
                           noise="ref4" if cond == "ref4" else "clean", duration_s=duration,
                           **{PR: late, "probe_rmse_early": 37 + rng.normal(0, 1), "rmse_free_final": late - 1,
                              "formation_time_s": 100 + rng.normal(0, 10), "probe_rmse_t300": late,
                              "weight_resid_rms_deg": 0.5 * late + rng.normal(0, 0.1),
                              "weight_resid_rms_t120": 0.5 * late, "weight_resid_rms_t300": 0.5 * late,
                              "weight_resid_rms_t600": 0.5 * late, "occ_slope": 0.95, "occ_slope_dwell": 0.965,
                              "dwell_rms_deg": 1.0 + 0.1 * effect.get(rule, 0), "reference_part_rms_deg": 1.0,
                              "corr_resid_dwell": 0.99 if cond == "tf" else 0.8,
                              "rms_ratio_resid_dwell": 1.0 if cond == "tf" else 1.3, "track_rmse": 4.0,
                              "eq6_budget_rel_dev": 0.0 if not rule.endswith("u") else 0.5,
                              "budget_matched": not rule.endswith("u"), "eta_speed_corr": 0.5,
                              "n_eff_median": 100.0, "gate_autocorr_s": 0.5, "upd_frac_slow": 0.3,
                              "nominal_frac_slow_eq6": 0.3, "lag_gate_weighted_overall_deg": 1.0,
                              "lag_gate_weighted_deg": [0.1] * 7, "template_sha256": "x" if cond in ("tf", "pf") else None,
                              "gate_values_multiset_equal": True if rule.startswith("shuf") else None,
                              "gate_heading_alloc_shape_l1_vs_src": 0.0 if rule.startswith("apsi_") else None,
                              "gate_zeroed_src_mass_frac": 0.0, "gate_capped_src_mass_frac": 0.0,
                              "gate_tau_D_lowD_s": 0.5, "code_sha256": "synthetic"})
                (d / f"{name}.json").write_text(json.dumps(row), encoding="utf-8")
                if npz:
                    cues = np.arange(16) * 22.5
                    resp = cues + rng.normal(0, late / 1.5, (2, 16))
                    np.savez(d / f"{name}.npz", probe_cues=cues, probe_times_saved=np.array([300.0, 600.0]),
                             probe_resp_all=resp % 360)


class A:
    tag = ""
    orig_dirs = []


def test_all_branches():
    rng = np.random.default_rng(0)
    with tempfile.TemporaryDirectory() as t:
        out = Path(t)
        SF.OUT = out
        SA.OUTA = out
        eff = {"DA_k10": -2.2, "alloc_DA_k10": -0.8, "vabs": -2.2, "apsi_DA_k10_d1": -1.5, "shuf_DA_k10": -1.4,
               "apsiuni_d1": -1.3, "shuf_vabs": -1.3, "apsi_vabs_d1": -1.5}
        eff.update({f"apsi_DA_k10_d{d:g}": -1.5 + 0.03 * d for d in SA.DPSI})
        _fake_rows("a1", "clean", SF.A1_RULES, eff, rng, out)
        _fake_rows("a2tf", "tf", SF.A2_CORE, {"DA_k10": -1.0, "apsi_DA_k10_d1": -1.0, "vabs": -1.0}, rng, out)
        _fake_rows("a2pf", "pf", ["fixed", "DA_k10", "alloc_DA_k10"], {"DA_k10": -1.5}, rng, out)
        _fake_rows("a2ref", "ref4", SF.A2_CORE, {"DA_k10": -1.5}, rng, out)
        _fake_rows("a3", "clean", SF.A3_RULES, {r: -1.0 for r in SF.A3_RULES if r != "fixed"}, rng, out, 300.0)
        _fake_rows("a5", "ds", SF.A5_RULES, {"DA_k10": -2.2, "vabs": -2.2, "alloc_DA_k10": -0.8}, rng, out)
        _fake_rows("a5clip", "dsclip450", ["fixed", "DA_k10", "vabs"], {"DA_k10": -2.0}, rng, out)
        _fake_rows("a6", "clean", SF.A6_RULES, {r: -1.0 for r in SF.A6_RULES if r != "fixed"}, rng, out, 300.0)
        _fake_rows("a7", "clean", SF.A7_RULES, {"pause10": 1.0, "move10": -1.5}, rng, out, npz=True)
        a = A()
        a.orig_dirs = [str(out / "a1")]
        for fn in (SA.cmd_a1, SA.cmd_a2, SA.cmd_a3, SA.cmd_a5, SA.cmd_a6, SA.cmd_a7):
            fn(a)
        fam = pd.read_csv(out / "heading_allocation" / "family.csv")
        assert fam.family_complete.all() and len(fam) == 3
        assert set(fam.status) <= {"different_DAk10_better", "different_control_better", "equivalent",
                                   "significant_within_bound", "inconclusive", "different", "not_established"}
        f2 = pd.read_csv(out / "target_manipulation" / "family.csv")
        assert f2.family_complete.all() and len(f2) == 2
        det = pd.read_csv(out / "virtual_interventions" / "detectability.csv")
        assert len(det) > 0 and det.power_paired.between(0, 1).all()
        summ = (out / "heading_allocation" / "summary.txt").read_text(encoding="utf-8")
        assert "结局判定" in summ
    return "A1/A2/A3/A5/A6/A7 分析在合成结果上完整运行；A1、A2 检验族完整，判定与功效表正常输出"


if __name__ == "__main__":
    import io
    import contextlib
    buf = io.StringIO()
    try:
        with contextlib.redirect_stdout(buf):
            msg = test_all_branches()
        print(f"PASS test_all_branches: {msg}")
    except AssertionError as e:
        print(buf.getvalue()[-3000:])
        print(f"FAIL test_all_branches: {e}")
        sys.exit(1)

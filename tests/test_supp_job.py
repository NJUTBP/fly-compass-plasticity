"""job_supp 与 p0_4_formation.job_form 的逐字段回归测试 + 新规则/新条件的端到端冒烟测试。

为在无 numba 的环境中可运行，冻结探针的静置时间由 2 s 缩短为 0.2 s（两个实现同时替换，比较仍然有效）；
本地有 numba 时用 --full-probe 恢复正式探针设置。学习期为数秒，只用于检验代码路径，不是实验结果。
运行：python tests/test_supp_job.py [--full-probe]
"""
import json
import sys
import tempfile
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "experiments"))

import numpy as np  # noqa: E402

import map_formation as P4  # noqa: E402
import mechanistic_controls as SF  # noqa: E402
from hdx import probes as PR  # noqa: E402
from hdx import template as TP  # noqa: E402

FULL = "--full-probe" in sys.argv
_real_probe = PR.frozen_probe


def _probe(W, **kw):
    return _real_probe(W, **({**kw} if FULL else {**kw, "settle_s": 0.2}))


P4.frozen_probe = _probe
SF.frozen_probe = _probe


class A:
    pass


def _job(rule, cond="clean", fly="f06", start=150.0, max_s=3.0, probe_times=(1.5, 3.0), snap_s=1.5, template=""):
    a = A()
    a.rules, a.conds, a.flies, a.starts, a.quick, a.max_s = [rule], [cond], [fly], [start], False, max_s
    a.calib = str(ROOT / P4.CALIB)
    a.template = template or str(SF.TEMPLATE)
    job = SF.make_jobs("a1", a)[0]
    job.update(tile=1, probe_times=list(probe_times), snap_s=snap_s)
    return job


def _cmp(a, b):
    if isinstance(a, float) and isinstance(b, float) and np.isnan(a) and np.isnan(b):
        return True
    return a == b


def test_regression_against_job_form():
    out = []
    with tempfile.TemporaryDirectory() as t1, tempfile.TemporaryDirectory() as t2:
        for rule in ("fixed", "DA_k10", "alloc_DA_k10", "vabs"):
            job = _job(rule)
            ra = P4.job_form(dict(job), Path(t1))
            rb = SF.job_supp(dict(job), Path(t2))
            diff = [k for k in ra if not _cmp(ra[k], rb.get(k))]
            assert not diff, f"{rule}: 与 job_form 不同的字段 {diff[:6]}"
            # 用 with 及时关闭 NPZ 文件句柄，避免临时目录清理时文件被占用。
            with np.load(Path(t1) / f"{job['name']}.npz") as za, np.load(Path(t2) / f"{job['name']}.npz") as zb:
                bad = [k for k in za.files if not np.array_equal(za[k], zb[k])]
            assert not bad, f"{rule}: NPZ 不同 {bad}"
            out.append(f"{rule}({len(ra)} 字段)")
    return "与 job_form 逐字段、逐数组相同：" + "，".join(out)


def test_new_rules_end_to_end():
    out = []
    with tempfile.TemporaryDirectory() as t:
        for rule in ("apsi_DA_k10_d1", "shuf_DA_k10", "apsiuni_d1", "vpow0.5", "vsat20", "DAk10_Km2",
                     "DA_k10_pp50m", "DA_k10_pp50u", "pause10", "move10_s2"):
            row = SF.job_supp(_job(rule, probe_times=(3.0,)), Path(t))
            dev = row["eq6_budget_rel_dev"]
            if row["budget_matched"]:
                assert abs(dev) < 1e-12, f"{rule}: Eq. (6) 偏差 {dev:.2e}"
            else:
                assert abs(dev - 0.5) < 1e-9, f"{rule}: 预期多 50%，实际 {dev:+.3f}"
            assert np.isfinite(row["rmse_free_final"])
            if rule.startswith(("apsi", "shuf")):
                assert row["gate_budget_rel_error"] < 1e-12
            if rule == "shuf_DA_k10":
                assert row["gate_values_multiset_equal"] and row["gate_cell_sum_max_rel_dev"] < 1e-12
                assert 0.0 <= row["gate_mix_frac"] <= 1.0
            out.append(f"{rule} {dev:+.1e}")
    return "Eq. (6) 偏差：" + "，".join(out)


def test_tf_pf_and_despike_end_to_end():
    with tempfile.TemporaryDirectory() as t:
        tpl = dict(kind_primary="vonmises", par=[0.09, 0.66, 7.0], fit={}, table=list(
            TP.vonmises(TP.kernel_grid(TP.NBINS), 0.09, 0.66, 7.0)), sources=["test"], note="TEST ONLY")
        tp = Path(t) / "tpl.json"
        TP.save_template(tpl, tp)
        rows = {}
        for cond in ("clean", "tf", "tfemp", "pf"):
            job = _job("fixed", cond=cond, max_s=6.0, probe_times=(6.0,), snap_s=3.0, template=str(tp))
            rows[cond] = SF.job_supp(job, Path(t))
        assert rows["tf"]["target"] == "tf" and rows["pf"]["target"] == "pf"
                # 先把权重读入内存并关闭 NPZ 文件句柄。
        with np.load(Path(t) / f"{_job('fixed', cond='tf', template=str(tp))['name']}.npz") as z:
            W_tf = z["W_final"]
        with np.load(Path(t) / f"{_job('fixed', cond='clean')['name']}.npz") as z:
            W_cl = z["W_final"]
        with np.load(Path(t) / f"{_job('fixed', cond='tfemp', template=str(tp))['name']}.npz") as z:
            W_emp = z["W_final"]
        assert not np.array_equal(W_tf, W_cl), "TF 与常规权重相同"
        c_tf, c_cl = rows["tf"]["corr_resid_dwell"], rows["clean"]["corr_resid_dwell"]
        assert c_tf > 0.95, f"TF 学到的残差与驻留分量相关 {c_tf:.3f}（预设实现校验 > 0.95）"
        d_emp = float(np.max(np.abs(W_emp - W_tf)))
        assert d_emp < 1e-5, f"表格模板与解析模板的权重差 {d_emp:.2e}"
        rds = SF.job_supp(_job("DA_k10", cond="ds", start=0.0, max_s=6.0, probe_times=(6.0,), snap_s=3.0), Path(t))
        assert rds["traj"] == "ds" and rds["traj_n_replaced"] > 0
        return (f"TF：残差–驻留相关 {c_tf:.4f}（常规 {c_cl:.4f}）；表格模板权重差 {d_emp:.1e}；"
                f"去尖峰轨迹替换 {rds['traj_n_replaced']} 个采样，运行正常")


if __name__ == "__main__":
    ok = True
    for name, fn in list(globals().items()):
        if name.startswith("test_") and callable(fn):
            try:
                print(f"PASS {name}: {fn()}", flush=True)
            except AssertionError as e:
                ok = False
                print(f"FAIL {name}: {e}", flush=True)
    sys.exit(0 if ok else 1)

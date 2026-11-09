"""轨迹处理、补充统计与 EPG 模板的单元测试（不跑网络）。运行：python tests/test_traj_stats_template.py"""
import sys
import tempfile
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

import numpy as np  # noqa: E402

from hdx import inputs  # noqa: E402
from hdx import stats_ext as SX  # noqa: E402
from hdx import template as TP  # noqa: E402
from hdx import trajectories as TR  # noqa: E402
from hdx.params import DT, theta  # noqa: E402


def test_process_velocity_identical_to_original():
    for fly in ("f06", "f25"):
        a = inputs.fly_velocity(fly)
        b = TR.process_velocity(TR.raw_velocity_deg(fly), DT, 600.0)
        assert np.array_equal(a, b), f"{fly}: 复写的插值/取整/限幅与 inputs.fly_velocity 不同"
    assert TR.velocity_variant("f06", "orig") is inputs.fly_velocity("f06")
    return "process_velocity(clip=600) 与 inputs.fly_velocity 逐位相同；orig 变体返回同一数组"


def test_time_grids_50ms_to_step():
    raw = TR.raw_velocity_deg("f08")
    v = TR.process_velocity(raw, DT, 600.0)
    n = len(raw)
    assert len(v) == len(np.arange(0, (n - 1) * 0.05, DT))
    idx = np.arange(0, len(v), 250)
    ref = np.clip(np.round(raw[: len(idx)], 2), -600, 600)
    assert np.max(np.abs(v[idx] - ref)) <= 0.0100001, np.max(np.abs(v[idx] - ref))
    return f"50 ms 采样点落在第 250k 个积分步上（{len(idx)} 个点，误差 ≤ 0.01 °/s 的取整）"


def test_spike_rules_synthetic():
    base = np.zeros(40)
    v = base.copy()
    v[10], v[11] = -1510.0, 1432.0                       # 反向双跳（伪迹特征）
    v[20:27] = [-77, 73, 304, 413, 331, 209, 73]         # 平滑转弯峰值（不应判为尖峰）
    v[33] = 950.0                                        # 从静止突然跳出的单点
    m, parts = TR.detect_spikes(v)
    assert m[10] and m[11], "双跳未被识别"
    assert not m[20:27].any(), f"平滑转弯被误判：{np.where(m[20:27])[0]}"
    assert m[33], "孤立单点未被识别"
    w = TR.replace_linear(v, m)
    assert np.array_equal(w[~m], v[~m]), "未命中的采样被改动"
    assert abs(w[10] - (v[9] + (v[12] - v[9]) / 3)) < 1e-12
    e = np.zeros(10)
    e[0] = 900.0
    assert not TR.detect_spikes(e)[0][0], "首个采样没有左邻，不应判为尖峰"
    return "双跳与孤立单点被识别；304→413→331 的平滑转弯不被误判；插值只改命中点"


def test_real_data_spike_counts_and_variants():
    rows = TR.current_fly_table()
    by = {r["fly"]: r for r in rows}
    assert by["f08"]["n_spikes"] == 0 and by["f25"]["n_spikes"] == 0
    rep = TR.variant_report("f08", "ds")
    assert rep["identical_to_orig"], rep
    rep6 = TR.variant_report("f06", "ds")
    assert rep6["n_replaced"] > 0 and not rep6["identical_to_orig"]
    counts = ", ".join(f"{r['fly']} {r['n_spikes']}" for r in rows)
    return f"尖峰命中数：{counts}；f06 去尖峰后净转角改变 {rep6['net_turn_change_deg']:.1f}°"


def test_input_stats():
    s = TR.input_stats(np.full(12000, 360.0 / 600 / 0.05 * 0.05 * 20))
    assert s["occ_nonuniformity"] < 0.01 and s["stationary_frac"] == 0.0, s
    s0 = TR.input_stats(np.zeros(12000))
    assert s0["stationary_frac"] == 1.0 and s0["occ_nonuniformity"] > 0.99
    return "匀速旋转的不均匀度≈0，静止的≈1"


def test_tost_and_ratio_and_spearman():
    rng = np.random.default_rng(1)
    d = rng.normal(0.0, 0.05, 8)
    r = SX.tost_paired(d, 0.5)
    assert r["equivalent"] and r["ci90_low"] > -0.5 and r["ci90_high"] < 0.5
    from scipy import stats as sps
    m, se = d.mean(), d.std(ddof=1) / np.sqrt(8)
    assert abs(r["tost_p_lower"] - sps.t.sf((m + 0.5) / se, 7)) < 1e-15
    r2 = SX.tost_paired(rng.normal(0.6, 0.05, 8), 0.5)
    assert not r2["equivalent"]
    r3 = SX.tost_paired(np.array([-1.0, 1.0, -1.0, 1.0, -0.8, 0.8, -1.2, 1.2]), 0.5)
    assert not r3["equivalent"] and r3["min_equivalence_bound"] > 0.5
    num = np.array([1.0, 2, 3, 4])
    den = np.array([2.0, 4, 6, 8])
    q = SX.ratio_of_means(num, den)
    assert abs(q["estimate"] - 0.5) < 1e-12 and abs(q["ci_low"] - 0.5) < 1e-12
    sp = SX.spearman_exact(np.arange(8), np.arange(8) * 2.0)
    assert abs(sp["rho"] - 1) < 1e-12 and abs(sp["p_exact"] - 2 / 40320) < 1e-12, sp
    x = np.repeat(np.arange(8.0), 4)
    y = 2 * x + rng.normal(0, 0.1, 32)
    b = SX.cluster_boot_slope(x, y, np.repeat(np.arange(8), 4), n_boot=500)
    assert 1.9 < b["slope"] < 2.1 and b["n_clusters"] == 8
    return "TOST 与手算一致；等效/不等效/不确定三种情形正确；比值、精确 Spearman、簇 bootstrap 正常"


def test_template_recovery_and_table():
    rng = np.random.default_rng(2)
    th = theta(64)
    c = rng.uniform(-np.pi, np.pi, 4000)
    par = (0.09, 0.66, 7.0)
    E = TP.vonmises(th[None, :] - c[:, None], *par)
    ph = np.arctan2(E @ np.sin(th), E @ np.cos(th))
    assert np.max(np.abs(np.angle(np.exp(1j * (ph - c))))) < 1e-9
    sums, cnt = TP.aligned_profile_accumulate(E, ph)
    tpl = TP.build_template(sums, cnt, sources=["synthetic"])
    got = tpl["par"]
    assert abs(got[0] - par[0]) < 2e-3 and abs(got[1] - par[1]) < 3e-3 and abs(got[2] - par[2]) < 0.05, got
    assert tpl["fit"]["r2"] > 0.9999
    grid = TP.kernel_grid(TP.NBINS)
    tab = np.asarray(tpl["table"])
    assert np.max(np.abs(tab - TP.vonmises(grid, *par))) < 5e-3
    with tempfile.TemporaryDirectory() as tmp:
        TP.save_template(tpl, Path(tmp) / "t.json")
        a = TP.load_template(Path(tmp) / "t.json", "vonmises")
        b = TP.load_template(Path(tmp) / "t.json", "table")
        assert a["tf_kind"] == 0 and b["tf_kind"] == 1
    return f"合成 bump 的参数恢复 {np.round(got, 4).tolist()}（真值 {list(par)}）；表格往返一致"


if __name__ == "__main__":
    ok = True
    for name, fn in list(globals().items()):
        if name.startswith("test_") and callable(fn):
            try:
                print(f"PASS {name}: {fn()}")
            except AssertionError as e:
                ok = False
                print(f"FAIL {name}: {e}")
    sys.exit(0 if ok else 1)

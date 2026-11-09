"""A1/A3/A6/A7 门控构造的正确性测试（不跑网络，只用真实轨迹 f06 的一段 60 s）。

检验的是定义本身：Eq. (6) 预算、朝向分配是否精确复现来源门控、门控是否只依赖朝向、区内打乱是否精确保留
每个格子的总量与取值多重集并破坏与运动的对齐、形状族与旧规则在重合点逐位相同、参数化 DA 在默认参数下
与原函数逐位相同等。运行：python tests/test_gates.py
"""
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "experiments"))

import numpy as np  # noqa: E402

from hdx import gates as G  # noqa: E402
from hdx import inputs  # noqa: E402
from hdx.params import BIN, DT  # noqa: E402
from hdx.signals import bin_means, build_rate, dopamine_steady, presyn_gate  # noqa: E402
from hdx.sim import cue_path  # noqa: E402

S = 0.037037
_X = {}


def _inputs(seconds=60.0, fly="f06", start=20.0):
    key = (seconds, fly, start)
    if key in _X:
        return _X[key]
    v_full = inputs.fly_velocity(fly)
    s0 = int(round(start / DT))
    T = int(round(seconds / DT))
    v = np.ascontiguousarray(v_full[s0:s0 + T])
    burn = np.ascontiguousarray(v_full[s0 - int(30 / DT):s0])
    nb = -(-T // BIN)
    da = inputs.dopamine(v, burn_in=burn) / 2.1 * S
    mu = cue_path(v)
    th = np.arange(1, 65) * 2 * np.pi / 64
    bend = np.minimum(np.arange(nb) * BIN + BIN - 1, T - 1)
    g = np.exp(15.0 * np.cos(th[None, :] - mu[bend][:, None])) / np.exp(15.0)
    pre = presyn_gate(g)
    opp = pre.sum(axis=1)
    dak10 = inputs.dopamine(v, burn_in=burn, speedup=10.0) / 2.1 * S
    src, _ = build_rate("DA_k10", da, v, opp, da_alt={"10": dak10}, v_burn=burn)
    x = dict(v=v, burn=burn, T=T, da=da, mu=mu, pre=pre, opp=opp, src=src, h=G.step_heading_deg(mu, np.pi))
    _X[key] = x
    return x


def test_heading_conventions():
    mu = np.array([0.1, 0.2, 0.3])
    h = G.step_heading_deg(mu, start_rad=np.pi)
    assert np.allclose(h, np.degrees([np.pi, 0.1, 0.2]) % 360), h
    k, K = G.heading_bins(np.array([359.6, 0.4, 0.6, 180.0, 359.4]), 1.0)
    assert K == 360 and list(k) == [0, 0, 1, 180, 359], k
    k, K = G.heading_bins(np.array([2.8, 2.82]), 5.625)
    assert K == 64 and list(k) == [0, 1], k
    try:
        G.heading_bins(np.zeros(3), 7.0)
        raise AssertionError("7° 不应被接受（360/7 非整数）")
    except ValueError:
        pass
    return "t=0 取起点、t≥1 取 mu[t−1]；箱中心 kΔψ、0/360 环绕正确；非整数 K 被拒绝"


def test_alloc_psi_reproduces_source_allocation():
    x = _inputs()
    out = []
    l1s = {}
    for dpsi in (1.0, 5.625, 22.5):
        eta, info = G.heading_alloc_rate(x["src"], x["h"], dpsi, x["da"], x["opp"], x["pre"])
        assert info["budget_rel_error"] < 1e-12, info["budget_rel_error"]
        z, c = info["zeroed_src_mass_frac"], info["capped_src_mass_frac"]
        assert info["heading_alloc_shape_l1_vs_src"] <= 2 * z + 2 * c + 1e-9, info
        k, K = G.heading_bins(x["h"], dpsi)
        spread = max((np.ptp(eta[k == kk]) for kk in np.unique(k)), default=0.0)
        assert spread == 0.0, f"Δψ={dpsi}: 同一朝向箱内门控不恒定（{spread}）"
        l1s[dpsi] = info["channel_alloc_l1_vs_src"]
        out.append(f"Δψ={dpsi}: 通道 L1={l1s[dpsi]:.4f}, 置零质量 {z:.2e}, 截断 {c:.2e}")
    assert l1s[1.0] < 0.02, l1s
    assert l1s[22.5] > l1s[1.0], l1s
    return "；".join(out)


def test_alloc_psi_uniform_equalizes():
    x = _inputs()
    eta, info = G.heading_alloc_rate(np.ones(x["T"]), x["h"], 1.0, x["da"], x["opp"], x["pre"], uniform=True)
    k, K = G.heading_bins(x["h"], 1.0)
    O = np.bincount(k, minlength=K)
    M = G.heading_mass(eta, k, K)
    g = (1.0 / np.maximum(O, 1e-12))
    kept = O > 1e-3 * O.max()
    med = np.median(g[kept])
    free = kept & (g / med < 50.0)
    rel = np.ptp(M[free]) / M[free].mean()
    assert rel < 1e-9, rel
    assert info["budget_rel_error"] < 1e-12
    return f"未截断的箱质量相同（相对极差 {rel:.1e}）；截断箱比例 {info['capped_bins_frac']:.3f}"


def test_cell_shuffle_preserves_cells_and_breaks_alignment():
    x = _inputs()
    rng = np.random.default_rng(np.random.SeedSequence([1, 2, 3]))
    eta, info = G.cell_shuffle(x["src"], x["h"], 1.0, 60.0, rng, x["da"], x["opp"], x["pre"])
    assert info["cell_sum_max_rel_dev"] < 1e-12, info
    assert info["values_multiset_equal"], info
    assert info["budget_rel_error"] < 1e-12
    assert info["heading_alloc_l1_vs_src"] < 1e-3, info
    eta2, _ = G.cell_shuffle(x["src"], x["h"], 1.0, 60.0, np.random.default_rng(np.random.SeedSequence([1, 2, 3])),
                             x["da"], x["opp"], x["pre"])
    assert np.array_equal(eta, eta2), "同一种子结果不同"
    eta3, _ = G.cell_shuffle(x["src"], x["h"], 1.0, 60.0, np.random.default_rng(99), x["da"], x["opp"], x["pre"])
    assert not np.array_equal(eta, eta3), "不同种子结果相同"
    vb = bin_means(np.abs(x["v"]))
    c_src = np.corrcoef(bin_means(x["src"]), vb)[0, 1]
    c_shf = np.corrcoef(bin_means(eta), vb)[0, 1]
    assert c_shf < c_src, (c_src, c_shf)
    f_src = G.speed_mass_fractions(x["src"], x["v"], x["opp"])["nominal_frac_slow"]
    f_shf = G.speed_mass_fractions(eta, x["v"], x["opp"])["nominal_frac_slow"]
    assert f_shf > f_src, (f_src, f_shf)
    return (f"格子总量最大相对偏差 {info['cell_sum_max_rel_dev']:.1e}；与 |v| 相关 {c_src:.2f}→{c_shf:.2f}；"
            f"慢速期名义机会 {f_src:.3f}→{f_shf:.3f}")


def test_block_shuffle_bias_demonstration():
    """说明为何不用 50 ms 块打乱：块按中心朝向分格，快速扫过的门控量被集中到停顿朝向，朝向分配改变。"""
    x = _inputs()
    T = x["T"]
    blk = 250
    nblk = T // blk
    k, K = G.heading_bins(x["h"], 1.0)
    kc = k[np.arange(nblk) * blk + blk // 2]
    w = (np.arange(nblk) * blk * DT // 60).astype(np.int64)
    cell = w * K + kc
    rng = np.random.default_rng(5)
    o_t = np.lexsort((np.arange(nblk), cell))
    o_r = np.lexsort((rng.random(nblk), cell))
    src_b = x["src"][:nblk * blk].reshape(nblk, blk)
    out = np.empty_like(src_b)
    out[o_t] = src_b[o_r]
    y = np.concatenate([out.ravel(), x["src"][nblk * blk:]])
    l1_block = G.rel_l1(G.heading_mass(y, k, K), G.heading_mass(x["src"], k, K))
    eta, info = G.cell_shuffle(x["src"], x["h"], 1.0, 60.0, np.random.default_rng(5), x["da"], x["opp"])
    assert l1_block > 10 * max(info["heading_alloc_l1_vs_src"], 1e-6), (l1_block, info["heading_alloc_l1_vs_src"])
    return f"1° 朝向分配 L1：50 ms 块打乱 {l1_block:.3f}，逐步打乱 {info['heading_alloc_l1_vs_src']:.1e}"


def test_shape_family_matches_legacy():
    x = _inputs()
    e_vabs, _ = build_rate("vabs", x["da"], x["v"], x["opp"])
    e_p1, _, _ = G.budget_match(G.vpow(x["v"], 1.0), x["da"], x["opp"])
    assert np.array_equal(e_vabs, e_p1), "vpow1 与 vabs 不同"
    e_v2, _ = build_rate("v2", x["da"], x["v"], x["opp"])
    e_p2, _, _ = G.budget_match(G.vpow(x["v"], 2.0), x["da"], x["opp"])
    d2 = float(np.max(np.abs(e_v2 - e_p2)) / np.max(e_v2))
    assert d2 < 1e-14, d2
    e_fix, _ = build_rate("fixed", x["da"], x["v"], x["opp"])
    e_p0, _, _ = G.budget_match(G.vpow(x["v"], 0.0), x["da"], x["opp"])
    assert np.array_equal(e_fix, e_p0), "vpow0 与 fixed 不同"
    s = G.vsat(np.array([0.0, 5.0, 10.0, 50.0, -400.0]), 20.0)
    assert np.allclose(s, [0, 0.25, 0.5, 1, 1])
    return f"vpow1≡vabs、vpow0≡fixed（逐位）；vpow2 与 v2 最大相对差 {d2:.1e}"


def test_dopamine_param_default_identical():
    x = _inputs(seconds=20.0)
    for k in (1.0, 10.0):
        a = inputs.dopamine(x["v"], burn_in=x["burn"], speedup=k)
        b = G.dopamine_param(x["v"], burn_in=x["burn"], speedup=k)
        assert np.array_equal(a, b), f"k={k}: 参数化 DA 与原函数不同"
    vv = np.linspace(-600, 600, 2401)
    assert np.array_equal(dopamine_steady(vv), G.dopamine_steady_param(vv)), "稳态函数不同"
    assert abs(G.tau_D(1.0) - 1.3 / 0.19) < 1e-12 and abs(G.tau_D(10.0) - 0.13 / 0.19) < 1e-12
    c = G.dopamine_param(x["v"], burn_in=x["burn"], speedup=10.0, Vmax=0.19 * 1.5)
    assert not np.array_equal(c, G.dopamine_param(x["v"], burn_in=x["burn"], speedup=10.0))
    try:
        G.dopamine_param(x["v"], foo=1.0)
        raise AssertionError("未知参数未报错")
    except KeyError:
        pass
    return f"k=1、10 与 inputs.dopamine 逐位相同；τ_D = {G.tau_D(1):.2f} s / {G.tau_D(10):.3f} s"


def test_opto_and_neff_and_classify():
    x = _inputs()
    base = x["src"]
    tot, c = G.da_plus_extra(base, G.pause_gate(x["v"]), 0.5, x["opp"])
    b0 = np.dot(bin_means(base), x["opp"])
    b1 = np.dot(bin_means(tot), x["opp"])
    assert abs(b1 / b0 - 1.5) < 1e-12, b1 / b0
    nb = 100
    pre = np.zeros((nb, 64))
    pre[:40, 3] = 1.0
    ne, _ = G.n_eff_channels(np.ones(nb * BIN), pre)
    assert abs(ne - 40.0) < 1e-9, ne
    cases = {"apsi_DA_k10_d1": ("apsi", {"src": "DA_k10", "dpsi": "1"}),
             "apsi_DA_k10_d5.625": ("apsi", {"src": "DA_k10", "dpsi": "5.625"}),
             "apsiuni_d1": ("apsiuni", {"dpsi": "1"}), "shuf_vabs": ("shuf", {"src": "vabs"}),
             "shuf_DA_k10_d2_w30": ("shuf", {"src": "DA_k10", "dpsi": "2", "win": "30"}),
             "vpow0.25": ("vpow", {"alpha": "0.25"}), "vsat160": ("vsat", {"vs": "160"}),
             "DAk10_Km2": ("dap", {"k": "10", "par": "Km", "val": "2"}),
             "DA_k10_pp50m": ("daextra", {"kind": "pp", "pct": "50", "mode": "m"}),
             "DA_k10_x1.5u": ("dascale", {"f": "1.5"}), "pause10": ("pause", {"thr": "10"})}
    for name, want in cases.items():
        assert G.classify(name) == want, (name, G.classify(name))
    for legacy in ("fixed", "DA_k10", "DA_k10_s30", "vabs", "v2", "move10", "move10_s2", "alloc_DA_k10", "Dss",
                   "vabs_lp0.7", "speed", "DA"):
        assert G.classify(legacy)[0] is None, legacy
    s1, k1 = G.run_seed(0, 150.0, "shuf_DA_k10")
    s2, k2 = G.run_seed(0, 150.0, "shuf_DA_k10")
    s3, k3 = G.run_seed(0, 300.0, "shuf_DA_k10")
    assert k1 == k2 and k1 != k3
    return "额外门控 = 1.5×；N_eff 正确；规则名解析与旧规则互不冲突；种子确定且区分起点"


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

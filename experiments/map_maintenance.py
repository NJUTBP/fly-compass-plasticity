"""已建立视觉地图在视觉输入噪声与突触权重噪声下的维持实验（Supplementary Figs. 8D–F, 10）。

子命令：
  analyze   读取 data/map_maintenance/summary.csv，执行 10 个随机种子的配对 Wilcoxon 检验与 Holm 校正
  run       使用 8 段果蝇行为角速度拼接序列运行 visual_noise 与 weight_noise 下的 6 种可塑性策略（10 个种子，2400 s）

  python experiments/map_maintenance.py analyze
  python experiments/map_maintenance.py run --workers 10
"""
import argparse
import random
from concurrent.futures import ProcessPoolExecutor, as_completed
from pathlib import Path

import _common  # noqa: F401
import numpy as np
import pandas as pd
from scipy.interpolate import interp1d
from scipy.stats import wilcoxon

from hdx import DATA_DIR, TRAJ_DIR
from hdx.inputs import dopamine, traj_path
from hdx.params import DT, N_DEFAULT
from hdx.stats import holm
from hdx.weights import W_rec, W_vis_original, load_pen

OUT = DATA_DIR / "map_maintenance"
SUMMARY_CSV = OUT / "summary.csv"

WTB_ORDER = ["f25", "f23", "f21", "f18", "f15", "f14", "f08", "f06"]
SEEDS = list(range(10))
DURATION_S = 2400.0


def concatenated_velocity(seed):
    """按给定随机种子打乱 8 段真实果蝇角速度并首尾拼接为 2400 s 序列（dt = 0.2 ms）。"""
    order = list(WTB_ORDER)
    random.Random(seed).shuffle(order)
    pieces = []
    for fly in order:
        data = np.load(traj_path(fly)) * 180 / np.pi
        old_t = np.arange(0, len(data) * 0.05, 0.05)
        new_t = np.arange(0, len(data) * 0.05, DT)
        resampled = interp1d(old_t, data, kind="linear", fill_value="extrapolate")(new_t)
        pieces.append(np.round(resampled, 2))
    velocity = np.clip(np.concatenate(pieces), -600, 600)
    old_t = np.linspace(0, len(velocity) * DT, len(velocity))
    new_t = np.linspace(old_t[0], old_t[-1], int((old_t[-1] - old_t[0]) / DT) + 1)
    velocity = interp1d(old_t, velocity, kind="linear", fill_value="extrapolate")(new_t)
    return np.round(velocity, 2)


def da_learning_rate(dop_series, kind="dop"):
    base = np.asarray(dop_series, dtype=float) / 2.1
    if kind == "dop":
        return base
    if kind == "mean_matched":
        return np.full_like(base, float(np.mean(base)))
    if kind == "dop_shift":
        shift = int(1200.0 / DT)
        return np.roll(base, shift if len(base) > shift else len(base) // 2)
    if kind == "const_low":
        return np.full_like(base, 0.01)
    raise ValueError(f"未知学习率策略 {kind!r}")


def simulate_maintenance(variant, v, eta, W_pen, duration_s=DURATION_S, seed=0):
    """在已建立的完美初始地图上运行 2400 s 维持实验（visual_noise 或 weight_noise）。"""
    n_steps = len(np.arange(0, duration_s, DT))
    W_vis = W_vis_original(N_DEFAULT).copy()
    W_rec_mat = W_rec(N_DEFAULT)
    s_hd = np.full(N_DEFAULT, 0.1)
    s_hr = np.full(N_DEFAULT, 0.1)
    g = np.zeros(N_DEFAULT)
    u = np.zeros(N_DEFAULT)
    th = np.arange(1, N_DEFAULT + 1) * 2 * np.pi / N_DEFAULT
    cth, sth = np.cos(th), np.sin(th)
    mu = np.pi
    v_curr = 0.0
    vis_noise = None
    if variant == "visual_noise":
        rng_v = np.random.default_rng(seed + 10_000)
        vis_noise = rng_v.normal(0.0, 0.05, size=(N_DEFAULT, n_steps))
    rng_w = np.random.default_rng(seed + 20_000)
    weight_step = int(50.0 / DT)
    rec_step = int(0.01 / DT)
    n_rec = (n_steps - 1) // rec_step
    phases = np.zeros(n_rec)
    headings = np.zeros(n_rec)
    coverages = []
    ir = 0

    for i in range(n_steps):
        if i % weight_step == 0:
            coverages.append(float(np.mean(W_vis.min(axis=1) < 0.4)))
            if variant == "weight_noise":
                W_vis = np.maximum(W_vis + rng_w.normal(0.0, 0.02, size=(N_DEFAULT, N_DEFAULT)), 0.0)
        a = float(eta[i])
        vis_curr = -(W_vis @ g)
        u[0::2] = 1.8 / (1.0 + np.exp(-0.1 * (-v_curr - 60.0)))
        u[1::2] = 1.8 / (1.0 + np.exp(-0.1 * (v_curr - 60.0)))
        pre = 1.0 / (1.0 + np.exp(-60.0 * (g - 0.78))) if a != 0.0 else None

        ih1 = np.maximum(W_rec_mat @ s_hd + vis_curr + W_pen @ s_hr + 4.0, 0.0)
        ip1 = np.maximum(0.8 * s_hd + u - 0.5, 0.0)
        dE1 = (DT / 0.02) * (-s_hd + (1.0 - s_hd) * ih1)
        dP1 = (DT / 0.7) * (-s_hr + (1.0 - s_hr) * ip1)
        if a != 0.0:
            post1 = np.maximum(1.0 - s_hd / 0.85, 0.0)
            q1 = pre[None, :] * (0.8 * post1[:, None] - W_vis)
            W2 = W_vis + a * DT * q1

        s_hd2 = s_hd + dE1
        s_hr2 = s_hr + dP1
        ih2 = np.maximum(W_rec_mat @ s_hd2 + vis_curr + W_pen @ s_hr2 + 4.0, 0.0)
        ip2 = np.maximum(0.8 * s_hd2 + u - 0.5, 0.0)
        dE2 = (DT / 0.02) * (-s_hd2 + (1.0 - s_hd2) * ih2)
        dP2 = (DT / 0.7) * (-s_hr2 + (1.0 - s_hr2) * ip2)
        s_hd = s_hd + 0.5 * (dE1 + dE2)
        s_hr = s_hr + 0.5 * (dP1 + dP2)
        if a != 0.0:
            post2 = np.maximum(1.0 - s_hd2 / 0.85, 0.0)
            q2 = pre[None, :] * (0.8 * post2[:, None] - W2)
            W_vis = W_vis + 0.5 * a * DT * (q1 + q2)

        if i > 0 and i % rec_step == 0 and ir < n_rec:
            phases[ir] = np.degrees(np.arctan2(np.dot(sth, s_hd), np.dot(cth, s_hd))) % 360.0
            headings[ir] = (np.degrees(mu) - 180.0) % 360.0
            ir += 1

        v_curr = float(v[i])
        mu = (mu + v_curr / 360.0 * 2.0 * np.pi * DT) % (2.0 * np.pi)
        g = np.exp(15.0 * np.cos(th - mu)) / np.exp(15.0)
        if vis_noise is not None:
            g = g + 0.6 * vis_noise[:, i]
            g_min, g_max = float(g.min()), float(g.max())
            g = (g - g_min) / (g_max - g_min) if g_max > g_min else np.zeros_like(g)

    err = (phases[:ir] - headings[:ir] + 180.0) % 360.0 - 180.0
    rmse_deg = float(np.sqrt(np.mean(err ** 2)))
    final_cov = float(np.mean(W_vis.min(axis=1) < 0.4))
    collapsed = [idx * 50.0 for idx, c in enumerate(coverages) if c < 0.5]
    return dict(rmse_deg=rmse_deg, final_coverage=final_cov,
                collapse_time_s=collapsed[0] if collapsed else np.nan)


def _run_one(task):
    variant, exp_label, da_sig, fixed_eta, k_val, seed = task
    n_steps = len(np.arange(0, DURATION_S, DT))
    v = concatenated_velocity(seed)[:n_steps + 10]
    W_pen = load_pen("npy")
    if k_val == 0:
        eta = np.full(n_steps, fixed_eta)
    else:
        dop = dopamine(v[:n_steps])
        eta = da_learning_rate(dop, da_sig)
    res = simulate_maintenance(variant, v, eta, W_pen, DURATION_S, seed)
    return dict(experiment=exp_label, variant=variant, seed=seed, k=k_val,
                condition="dopamine" if k_val == 1 else "fixed_eta",
                da_signal=da_sig, duration_s=DURATION_S, **res)


def cmd_run(args):
    OUT.mkdir(parents=True, exist_ok=True)
    tasks = []
    for variant in ("weight_noise", "visual_noise"):
        for seed in args.seeds:
            tasks.append((variant, variant, "dop", 0.03, 0, seed))
            tasks.append((variant, variant, "dop", 0.03, 1, seed))
            tasks.append((variant, f"{variant}_mean_matched", "mean_matched", 0.03, 1, seed))
            tasks.append((variant, f"{variant}_dop_shift", "dop_shift", 0.03, 1, seed))
            tasks.append((variant, f"{variant}_const_low", "const_low", 0.03, 1, seed))
            tasks.append((variant, f"{variant}_zero_plasticity", "dop", 0.0, 0, seed))
    rows = []
    with ProcessPoolExecutor(max_workers=args.workers) as ex:
        futs = [ex.submit(_run_one, t) for t in tasks]
        for idx, fut in enumerate(as_completed(futs), 1):
            r = fut.result()
            rows.append(r)
            print(f"[{idx}/{len(tasks)}] {r['experiment']} seed={r['seed']} k={r['k']} rmse={r['rmse_deg']:.2f}")
    df = pd.DataFrame(rows).sort_values(["experiment", "seed", "k"])
    df.to_csv(SUMMARY_CSV, index=False)
    print(f"Saved {SUMMARY_CSV}")


def series(df, label, k, metric):
    sub = df[(df.experiment == label) & (df.k == k)]
    return sub.set_index("seed")[metric]


def cmd_analyze(_):
    df = pd.read_csv(SUMMARY_CSV)
    rows = []
    for variant in ("weight_noise", "visual_noise"):
        for metric in ("rmse_deg", "final_coverage"):
            da = series(df, variant, 1, metric)
            others = {"Constant (0.03)": series(df, variant, 0, metric),
                      "Mean-matched": series(df, f"{variant}_mean_matched", 1, metric),
                      "Shifted DA (1200 s)": series(df, f"{variant}_dop_shift", 1, metric),
                      "Constant/3 (0.01)": series(df, f"{variant}_const_low", 1, metric),
                      "No plasticity": series(df, f"{variant}_zero_plasticity", 0, metric)}
            for name, other in others.items():
                d = (other - da).dropna()
                if len(d) == 0:
                    continue
                p = float(wilcoxon(d).pvalue) if len(d) >= 5 and np.any(d != 0) else np.nan
                rows.append(dict(variant=variant, metric=metric, contrast=f"{name} − DA", n=len(d),
                                 mean_diff=float(d.mean()), n_other_worse=int((d > 0).sum()), p_wilcoxon=p))
    out = pd.DataFrame(rows)
    prim = out.metric == "rmse_deg"
    out.loc[prim, "p_holm"] = holm(out.loc[prim, "p_wilcoxon"].to_numpy())
    OUT.mkdir(parents=True, exist_ok=True)
    out.round(4).to_csv(OUT / "contrasts.csv", index=False, encoding="utf-8-sig")
    print(out.round(3).to_string(index=False))


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = ap.add_subparsers(dest="cmd", required=False)
    sub.add_parser("analyze")
    r = sub.add_parser("run")
    r.add_argument("--seeds", type=int, nargs="+", default=SEEDS)
    r.add_argument("--workers", type=int, default=4)
    args = ap.parse_args()
    if args.cmd == "run":
        cmd_run(args)
    else:
        cmd_analyze(args)


if __name__ == "__main__":
    main()

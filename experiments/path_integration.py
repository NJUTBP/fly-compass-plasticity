"""路径积分（PEN 通路）增益审计、速度标定与 20 s 真实角速度黑暗回放。

子命令（按顺序）：
  gain       黑暗中恒定角速度：各变体 × 速度(±) × 8 个起始方向，测 bump 速度；另测零速漂移
  calibrate  为一个变体建立速度标定表（PEN 输入速度 → bump 速度），存为 JSON，供 --calib 使用
  behavior   8 只果蝇各 4 段 20 s 真实角速度的黑暗回放（可加 --calib）
  analyze    汇总成表、作图、对照预先设定的验收标准

例：
  python experiments/path_integration.py gain --workers 12
  python experiments/path_integration.py calibrate --variant lin_x3_fast --context uniform:0.25 --workers 12
  python experiments/path_integration.py calibrate --variant lin_x3_fast --context dark --workers 12
  python experiments/path_integration.py behavior --workers 12
  python experiments/path_integration.py behavior --variants lin_x3_fast --calib data/path_integration/calib_lin_x3_fast_dark.json --workers 12
  python experiments/path_integration.py analyze

context：dark = 先用原始地图看线索 2 s 再关灯；uniform:w0 = 线索一直可见但 R→EPG 为均匀 w0（无位置信息，
即从零学习开始时的状态）。地图形成实验使用 uniform 标定，黑暗回放使用 dark 标定。
"""
import argparse
import json

import _common  # noqa: F401  (设置路径与单线程)
import numpy as np

from hdx import DATA_DIR, inputs
from hdx import pi as PI
from hdx.params import DT
from hdx.probes import local_gain, pi_trial, wrap_deg
from hdx.runner import collect, run_jobs
from hdx.sim import bump_init, cue_path, run
from hdx.weights import W_vis_init

OUT = DATA_DIR / "path_integration"
SPEEDS = [15, 30, 60, 90, 180, 360]
STARTS = [0, 45, 90, 135, 180, 225, 270, 315]
CAL_GRID = [1, 2, 3, 5, 8, 12, 18, 25, 35, 50, 70, 100, 140, 200, 280, 400, 600]
# 验收标准（运行前确定，不按结果调整）
ACCEPT = dict(gain_lo=0.8, gain_hi=1.2, pos_sd_max=5.0, drift_max=1.0, err20_max=30.0)


def trial(v_true, cfg, context, start_deg=180.0, v_motor=None):
    if context == "dark":
        return pi_trial(v_true, Wpen=cfg["Wpen"], motor=cfg["motor"], prm=cfg["prm"],
                        start_deg=start_deg, v_motor=v_motor)
    w0 = float(context.split(":", 1)[1]) if ":" in context else 0.25
    Ts = int(round(0.5 / DT))
    v = np.concatenate([np.zeros(Ts), np.asarray(v_true, dtype=float)])
    vm = np.concatenate([np.zeros(Ts), np.asarray(v_true if v_motor is None else v_motor, dtype=float)])
    mu = cue_path(v, start=np.deg2rad(start_deg))
    r = run(v, 0.0, WB0=W_vis_init("uniform", w0=w0), muB=mu, plasticB=False, Wpen=cfg["Wpen"],
            motor=cfg["motor"], prm=cfg["prm"], v_motor=vm, E0=bump_init(center_rad=np.deg2rad(start_deg)))
    steps = r["rec_steps"]
    k0 = int(np.searchsorted(steps, Ts))
    ph = np.unwrap(r["phase"])
    return (np.degrees(ph[k0:] - ph[k0]), np.degrees(mu[steps[k0:] - 1] - mu[steps[k0] - 1]), r["amp"][k0:])


def job_speed(job, out_dir):
    cfg = PI.get(job["variant"])
    T = int(round(job["dur_s"] / DT))
    bump, true, amp = trial(np.full(T, float(job["v"])), cfg, job["context"], job["start"])
    k = min(200, len(bump) // 2)
    slope = float(np.polyfit(np.arange(k) * 0.01, bump[-k:], 1)[0])
    return {"bump_speed": slope, "gain": slope / job["v"] if job["v"] else float("nan"),
            "final_disp": float(bump[-1]), "amp_end": float(amp[-1])}


def job_behavior(job, out_dir):
    cfg = PI.get(job["variant"], job["calib"] or None)
    v_full = inputs.fly_velocity(job["fly"])
    win = int(round(20 / DT))
    s0 = inputs.window_starts(len(v_full), win, 4, skip_steps=int(5 / DT))[job["window"]]
    v = v_full[s0:s0 + win]
    vm = PI.motor_command(v, cfg["calib"])
    bump, true, amp = trial(v, cfg, job["context"], 180.0, v_motor=vm)
    err = wrap_deg(bump - true)
    out = {"rmse": float(np.sqrt(np.mean(err ** 2))), "local_gain": local_gain(bump, true),
           "net_turn": float(true[-1]), "amp_mean": float(np.mean(amp))}
    for s in (5, 10, 20):
        out[f"abs_err_{s}s"] = float(abs(err[min(len(err) - 1, int(s / 0.01) - 1)]))
    np.savez_compressed(out_dir / f"{job['name']}.npz", bump=bump[::10].astype(np.float32),
                        true=true[::10].astype(np.float32))
    return out


def cmd_gain(args):
    jobs = []
    for var in args.variants:
        for ctx in args.contexts:
            for start in STARTS:
                jobs.append(dict(name=f"gain_{var}_{ctx.replace(':', '')}_v+0_s{start}", kind="gain",
                                 variant=var, context=ctx, v=0.0, start=start, dur_s=3.0))
                for sp in SPEEDS:
                    for sign in (1, -1):
                        jobs.append(dict(name=f"gain_{var}_{ctx.replace(':', '')}_v{sign * sp:+d}_s{start}",
                                         kind="gain", variant=var, context=ctx, v=float(sign * sp),
                                         start=start, dur_s=3.0))
    run_jobs(jobs, job_speed, OUT / "gain", args.workers)


def cmd_calibrate(args):
    var, ctx = args.variant, args.context
    jobs = [dict(name=f"cal_{var}_{ctx.replace(':', '')}_v{sign * g:+d}_s{start}", kind="cal", variant=var,
                 context=ctx, v=float(sign * g), start=start, dur_s=3.0)
            for g in CAL_GRID for sign in (1, -1) for start in (0, 90, 180, 270)]
    run_jobs(jobs, job_speed, OUT / "calibrate", args.workers)
    df = collect(OUT / "calibrate")
    df = df[(df.variant == var) & (df.context == ctx)]
    pos = [float(df[df.v == g].bump_speed.mean()) for g in CAL_GRID]
    neg = [float(-df[df.v == -g].bump_speed.mean()) for g in CAL_GRID]
    cal = {"variant": var, "context": ctx, "v_cmd": CAL_GRID, "speed_pos": pos, "speed_neg": neg,
           "note": "speed_* 为恒定输入速度下 bump 的平均速度（deg/s）；motor_command 用它反解输入速度"}
    path = OUT / f"calib_{var}_{ctx.replace(':', '')}.json"
    path.write_text(json.dumps(cal, ensure_ascii=False, indent=1), encoding="utf-8")
    print(f"标定表：{path}\n  最高 bump 速度：+{max(pos):.0f} / −{max(neg):.0f} deg/s")


def cmd_behavior(args):
    jobs = []
    cal_tag = "cal" if args.calib else "raw"
    for var in args.variants:
        for fly in args.flies:
            for w in range(4):
                jobs.append(dict(name=f"beh_{var}_{cal_tag}_{fly}_w{w}", kind="behavior", variant=var,
                                 calib=args.calib or "", cal=cal_tag, context="dark", fly=fly, window=w))
    run_jobs(jobs, job_behavior, OUT / "behavior", args.workers)


def cmd_analyze(args):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    import pandas as pd
    lines = []
    if (OUT / "gain").exists():
        g = collect(OUT / "gain")
        g["speed"] = g.v.abs()
        tab = g[g.v != 0].groupby(["variant", "context", "speed"]).gain.mean().unstack("speed").round(2)
        pos_sd = (g[g.v.abs() == 90].groupby(["variant", "context", "v"]).final_disp.std()
                  .groupby(["variant", "context"]).max().rename("pos_sd_90"))
        drift = (g[g.v == 0].groupby(["variant", "context"]).bump_speed
                 .apply(lambda x: float(np.max(np.abs(x)))).rename("max_drift_v0"))
        summ = tab.join(pos_sd).join(drift)
        summ.to_csv(OUT / "gain_summary.csv", encoding="utf-8-sig")
        lines.append("== 黑暗恒速：增益（bump 速度 / 输入速度，未标定），位置依赖与零速漂移 ==\n" + summ.to_string())
    if (OUT / "behavior").exists():
        b = collect(OUT / "behavior")
        bs = b.groupby(["variant", "cal"]).agg(local_gain=("local_gain", "median"), rmse=("rmse", "median"),
                                               err20=("abs_err_20s", "median"), n=("rmse", "size"))
        bs["pass_gain"] = bs.local_gain.between(ACCEPT["gain_lo"], ACCEPT["gain_hi"])
        bs["pass_err20"] = bs.err20 < ACCEPT["err20_max"]
        bs.round(3).to_csv(OUT / "behavior_summary.csv", encoding="utf-8-sig")
        lines.append("== 真实行为黑暗回放（8 只果蝇 × 4 段 × 20 s，中位数）==\n" + bs.round(2).to_string())
    lines.append(f"验收标准：{ACCEPT}（增益与 20 s 误差看标定后的 behavior；pos_sd_90 与漂移看 gain）")
    text = "\n\n".join(lines)
    print(text)


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = ap.add_subparsers(dest="cmd", required=True)
    a = sub.add_parser("gain")
    a.add_argument("--variants", nargs="+", default=list(PI.VARIANTS))
    a.add_argument("--contexts", nargs="+", default=["dark"])
    a.add_argument("--workers", type=int, default=1)
    c = sub.add_parser("calibrate")
    c.add_argument("--variant", default=PI.DEFAULT)
    c.add_argument("--context", default="dark")
    c.add_argument("--workers", type=int, default=1)
    bh = sub.add_parser("behavior")
    bh.add_argument("--variants", nargs="+", default=list(PI.VARIANTS))
    bh.add_argument("--flies", nargs="+", default=inputs.FLIES)
    bh.add_argument("--calib", default="")
    bh.add_argument("--workers", type=int, default=1)
    sub.add_parser("analyze")
    args = ap.parse_args()
    {"gain": cmd_gain, "calibrate": cmd_calibrate, "behavior": cmd_behavior, "analyze": cmd_analyze}[args.cmd](args)


if __name__ == "__main__":
    main()

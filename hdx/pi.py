"""路径积分（PEN 通路）的实现变体与速度标定。P0-1 用来比较，P0-2 / P0-3 通过 --pi 选用。"""
import hashlib
import json
from pathlib import Path

import numpy as np

from .params import param_vector
from .weights import pen_weights

VARIANTS = {
    # 原模型：整组均匀、sigmoid 饱和的速度输入（黑暗中只能单向积分，约 50°/s 封顶）
    "orig_npy": dict(pen="npy", motor="original", tau_hr=0.7),
    "orig_mat": dict(pen="mat", motor="original", tau_hr=0.7),
    # 速度增量按 EPG bump 分配 + 旋转平均权重（双向对称，但约 55°/s 封顶）
    "bump_matavg": dict(pen="mat_rotavg", motor="bump", tau_hr=0.7),
    # 线性不饱和的速度增量；PEN 时间常数与 PEN→EPG 增益逐步加大，以提高 bump 最高速度
    "lin_matavg": dict(pen="mat_rotavg", motor="bumplin", tau_hr=0.7, k_lin=0.019),
    "lin_matavg_fast": dict(pen="mat_rotavg", motor="bumplin", tau_hr=0.1, k_lin=0.006),
    "lin_x2_fast": dict(pen="mat_rotavg", pen_scale=2.0, motor="bumplin", tau_hr=0.05, k_lin=0.004),
    "lin_x3_fast": dict(pen="mat_rotavg", pen_scale=3.0, motor="bumplin", tau_hr=0.05, k_lin=0.004),
    "lin_analytic_x3": dict(pen="analytic", pen_scale=3.0, motor="bumplin", tau_hr=0.05, k_lin=0.004),
}
# 开发时的快速测试（黑暗、恒速 2.5 s，未标定）：输入 30/90/300/500 °/s →
#   lin_matavg_fast  bump 67/111/148/157 °/s；lin_x3_fast  bump 124/218/310/335 °/s。
# 响应是压缩型的，因此必须用 P0-1 calibrate 做速度标定后再用于 P0-2 / P0-3。
DEFAULT = "lin_x3_fast"


def get(name, calib=None, *, weights_file=None, **prm_overrides):
    """返回 dict(name, Wpen, motor, prm, calib)。calib 为 P0-1 calibrate 生成的 JSON 路径或 None。"""
    if name not in VARIANTS:
        raise KeyError(f"未知路径积分变体 {name!r}，可选：{', '.join(VARIANTS)}")
    spec = VARIANTS[name]
    over = {k: spec[k] for k in ("tau_hr", "k_lin") if k in spec}
    over.update(prm_overrides)
    cal = json.loads(Path(calib).read_text(encoding="utf-8")) if calib else None
    if cal is not None and cal.get("variant") != name:
        raise ValueError(f"标定文件属于 {cal.get('variant')}，不是 {name}")
    Wpen = np.ascontiguousarray(pen_weights(spec["pen"], weights_file=weights_file) * float(spec.get("pen_scale", 1.0)))
    cfg = dict(name=name, Wpen=Wpen, motor=spec["motor"], prm=param_vector(**over), calib=cal)
    if weights_file is not None:
        cfg["weights_sha256"] = hashlib.sha256(Wpen.astype("<f8", copy=False).tobytes()).hexdigest()
    if cal is not None and cal.get("weights_sha256") != cfg.get("weights_sha256"):
        raise ValueError("The speed calibration does not match the effective PEN-to-EPG matrix. "
                         "Calibrate with the selected variant and weights.")
    return cfg


def motor_command(v_true, cal):
    """速度标定：给出真实角速度，返回应送入 PEN 的速度，使 bump 速度≈真实速度（超出标定范围时取最大值）。"""
    v_true = np.asarray(v_true, dtype=float)
    if cal is None:
        return np.ascontiguousarray(v_true)
    grid = np.asarray(cal["v_cmd"], dtype=float)
    out = np.zeros_like(v_true)
    for sign, key in ((1.0, "speed_pos"), (-1.0, "speed_neg")):
        speed = np.maximum.accumulate(np.maximum(np.asarray(cal[key], dtype=float), 0.0))
        speed = speed + np.arange(len(speed)) * 1e-9          # 保证严格递增
        mask = sign * v_true > 0
        out[mask] = sign * np.interp(sign * v_true[mask], np.r_[0.0, speed], np.r_[0.0, grid])
    return np.ascontiguousarray(out)

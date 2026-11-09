"""模型常数（与原 hdmodel.variants.Variant 的默认值相同）与参数向量。"""
import numpy as np

DT = 0.0002          # 积分步长 (s)
BIN = 50             # 10 ms = 50 步；记录、门控、可见度都以此为单位
N_DEFAULT = 64

# 内核按下标读取的参数顺序
P_NAMES = ("dt", "tau_hd", "tau_hr", "I_n", "I_hr", "W_hdhr", "s_max", "sat", "v_0", "kappa",
           "W_vis_max", "s_hd_0_vis", "s_vis_at", "s_vis_0", "k_lin", "ref_amp", "ref_kappa")
DEFAULTS = dict(dt=DT, tau_hd=0.02, tau_hr=0.7, I_n=4.0, I_hr=-0.5, W_hdhr=0.8, s_max=1.8, sat=0.1,
                v_0=60.0, kappa=15.0, W_vis_max=0.8, s_hd_0_vis=0.85, s_vis_at=60.0, s_vis_0=0.78,
                k_lin=0.019, ref_amp=0.0, ref_kappa=6.0)
# PEN 速度输入方式：original = 原代码（整组均匀、sigmoid 饱和）；bump = bump 对齐写法；
# bumplin = bump 对齐且线性不饱和（增量 = k_lin·[±v]₊）
MOTOR = {"original": 0, "bump": 1, "bumplin": 2}
CUE = {"single": 0, "dual": 1}


def param_vector(**overrides):
    unknown = set(overrides) - set(DEFAULTS)
    if unknown:
        raise KeyError(f"未知参数 {sorted(unknown)}，可选：{', '.join(P_NAMES)}")
    values = dict(DEFAULTS)
    values.update(overrides)
    return np.array([float(values[name]) for name in P_NAMES])


def theta(n=N_DEFAULT):
    """EPG 与 R 的偏好方向（弧度），与原代码相同：(1..n)·2π/n。"""
    return np.arange(1, n + 1) * 2 * np.pi / n

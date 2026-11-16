"""输入：8 只果蝇各自的角速度、窗口切分、多巴胺浓度。

8 个文件（f06 f08 f14 f15 f18 f21 f23 f25）来自不同果蝇，各约 600 s，是独立的重复单位。
"""
import numpy as np
from scipy.interpolate import interp1d

from . import TRAJ_DIR
from .jit import jit
from .params import DT

FLY_FILES = {
    "f06": "v_WTB_f06_1.npy", "f08": "v_WTB_f08_1.npy", "f14": "v_WTB_f14_1.npy",
    "f15": "v_WTB_f15_1.npy", "f18": "v_WTB_f18_1.npy", "f21": "v_WTB_f21_1.npy",
    "f23": "v_WTB_f23_1.npy", "f25": "v_WTB_f25_1.npy",
}
FLIES = list(FLY_FILES)
_CACHE = {}


def traj_path(fly):
    """返回指定果蝇角速度文件的路径（兼容 f25 的旧文件名 v_WTB_f25_1-Copy1.npy）。"""
    p = TRAJ_DIR / FLY_FILES[fly]
    if not p.exists() and fly == "f25":
        alt = TRAJ_DIR / "v_WTB_f25_1-Copy1.npy"
        if alt.exists():
            return alt
    return p


def fly_velocity(fly, dt=DT):
    """单只果蝇的角速度 (deg/s)：rad/s → deg/s，0.05 s 线性插值到 dt，保留两位小数，截断到 ±600。

    符号约定（保留原始记录的符号）：v > 0 为从上方看果蝇顺时针（向右）转动。P-EN 从 1 开始编号，v > 0
    驱动偶数编号的 P-EN_R（右侧 bridge），并使路标位置 mu = 积分 v 与 E-PG 鼓包同向移向更大的 theta（图 1A 中为逆时针）。
    v < 0 驱动奇数编号的 P-EN_L（左侧 bridge）。
    """
    key = (fly, dt)
    if key not in _CACHE:
        data = np.load(traj_path(fly)) * 180 / np.pi
        old_t = np.arange(len(data)) * 0.05
        new_t = np.arange(0, (len(data) - 1) * 0.05, dt)
        v = interp1d(old_t, data, kind="linear")(new_t)
        _CACHE[key] = np.clip(np.round(v, 2), -600, 600)
    return _CACHE[key]


def window_starts(total_steps, win_steps, n_win, skip_steps=0):
    """在 [skip, total) 内均匀放置 n_win 个不重叠窗口，返回起点（步）。"""
    avail = total_steps - skip_steps
    if n_win * win_steps > avail:
        raise ValueError(f"记录太短：需要 {n_win}×{win_steps} 步，只有 {avail} 步")
    gap = (avail - n_win * win_steps) // n_win
    return [skip_steps + gap // 2 + k * (win_steps + gap) for k in range(n_win)]


@jit
def _dopamine(v_deg, dt, speedup):
    n = v_deg.shape[0]
    D = np.zeros(n)
    lam0 = 0.09 / (1 + np.exp(-1.1 * (0 - 0.5)))
    for t in range(1, n):
        R = 0.73 * abs(v_deg[t - 1] / 180 * np.pi)
        up = (0.19 * D[t - 1]) / (1.3 + D[t - 1])
        rel = 0.09 / (1 + np.exp(-1.1 * (R - 0.5))) - lam0
        D[t] = D[t - 1] + speedup * (-up + rel) * dt
    return D


def dopamine(v_deg, dt=DT, burn_in=None, speedup=1.0):
    """多巴胺浓度 D(t)（D(0)=0）。
    burn_in：接在前面、只用来让 D 进入稳态的一段角速度，返回时去掉。
    speedup：把释放与摄取同时加快若干倍——稳态 D(|v|) 不变，只把时间常数缩短为 1/speedup。"""
    v = np.ascontiguousarray(v_deg, dtype=float)
    if burn_in is not None and len(burn_in):
        full = np.ascontiguousarray(np.concatenate([burn_in, v]))
        return _dopamine(full, dt, float(speedup))[len(burn_in):]
    return _dopamine(v, dt, float(speedup))


def window_with_burnin(v_full, start, length, burn_steps):
    """取窗口 v_full[start:start+length]，以及窗口前 burn_steps 步（不足时从记录末尾循环补齐）作 DA 预热。"""
    v = v_full[start:start + length]
    if start >= burn_steps:
        burn = v_full[start - burn_steps:start]
    else:
        burn = np.concatenate([v_full[len(v_full) - (burn_steps - start):], v_full[:start]])
    return np.ascontiguousarray(v), np.ascontiguousarray(burn)

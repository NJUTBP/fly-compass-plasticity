"""连接权重：原始视觉 / 递归核、R→EPG 的各种初始化、PEN→EPG 的各种实现。"""
import numpy as np

from . import WEIGHTS_DIR
from .params import theta


def ring_profile_to_matrix(profile):
    n = len(profile)
    shifted = np.concatenate([profile[n // 2:], profile[:n // 2]])
    i, j = np.indices((n, n))
    return shifted[np.abs(i - j)]


def ring_kernel(a, b, sigma, n=64):
    """与原 hdmodel.model.ring_kernel 相同。"""
    x = np.arange(-np.pi, np.pi, 2 * np.pi / n)[:n]
    return ring_profile_to_matrix(b + (a - b) * np.exp(-abs(x) ** 2 / (2 * sigma ** 2)))


def W_vis_original(n=64):
    """原始 R→EPG：对角 0、远处 0.8 的抑制核，即一张完美的拓扑地图。"""
    return ring_kernel(0, 0.8, np.pi / 4, n)


def W_rec(n=64):
    """EPG 递归核；n≠64 时按 64/n 缩放以保持积分强度。"""
    W = ring_kernel(0.6, -0.4, np.pi / 8, n)
    return W if n == 64 else W * (64.0 / n)


def rotate_columns(W, deg):
    """列（R）向前平移 deg 度（线性插值）。线索在 heading+deg 时，rotate_columns(W0, deg) 即正确地图。"""
    n = W.shape[1]
    s = deg / 360.0 * n
    lo = int(np.floor(s))
    f = s - lo
    return np.ascontiguousarray((1 - f) * np.roll(W, lo, axis=1) + f * np.roll(W, lo + 1, axis=1))


def W_vis_init(mode="original", n=64, w0=0.25, rotate_deg=0.0, noise=0.05, seed=0):
    """R→EPG 初始权重。
    original  原始完美地图
    rotated   原始地图整体平移 rotate_deg（刚性偏移）
    uniform   全部等于 w0：视觉只给全局抑制、不含位置信息（“从零学习”的推荐起点）
    random    w0 加高斯噪声后截到 [0, 0.8]
    shuffled  原始地图的列随机置换（拓扑被打乱，但每个 R 仍是正常的抑制核）
    """
    base = W_vis_original(n)
    rng = np.random.default_rng(seed)
    if mode == "original":
        return base.copy()
    if mode == "rotated":
        return rotate_columns(base, rotate_deg)
    if mode == "uniform":
        return np.full((n, n), float(w0))
    if mode == "random":
        return np.clip(w0 + noise * rng.standard_normal((n, n)), 0.0, 0.8)
    if mode == "shuffled":
        return np.ascontiguousarray(base[:, rng.permutation(n)])
    raise ValueError(f"未知的初始化方式 {mode!r}")


def load_pen(kind="npy", *, weights_file=None, n=64):
    """原始 PEN→EPG 权重：npy = data/W_hrhd_0.npy（主实验）；mat = data/W_hrd_0_new.mat（reverse）。"""
    if weights_file is not None:
        with open(weights_file, "rb") as f:
            W = np.load(f, allow_pickle=False)
        if not isinstance(W, np.ndarray) or W.shape != (n, n) or W.dtype.kind not in "iuf":
            raise ValueError(f"Expected a real {n} × {n} NumPy weight matrix in {weights_file}")
        W = np.ascontiguousarray(W, dtype=float)
        if not np.isfinite(W).all():
            raise ValueError(f"Nonfinite PEN-to-EPG weights in {weights_file}")
        return W
    if kind == "npy":
        W = np.load(WEIGHTS_DIR / "W_hrhd_0.npy")
    elif kind == "mat":
        from scipy.io import loadmat
        found = {k: v for k, v in loadmat(WEIGHTS_DIR / "W_hrd_0_new.mat").items() if not k.startswith("__")}
        W = found["W_hrd"] if "W_hrd" in found else next(iter(found.values()))
    else:
        raise ValueError(kind)
    return np.ascontiguousarray(np.asarray(W, dtype=float))


def rotation_average(W):
    """EPG 与 PEN 同时循环平移 2k（保留奇偶通道），k = 0..n/2-1，取平均：严格旋转等变。"""
    n = W.shape[0]
    acc = np.zeros_like(W, dtype=float)
    for k in range(n // 2):
        acc += np.roll(np.roll(W, 2 * k, axis=0), 2 * k, axis=1)
    return acc / (n // 2)


def pen_analytic(n=64, offset_deg=30.0, kappa=4.0, mean=0.05):
    """解析 PEN→EPG：偶数 PEN（响应 −v）投射到 −offset，奇数 PEN（+v）投射到 +offset，von Mises 形状。"""
    th = theta(n)
    W = np.empty((n, n))
    for j in range(n):
        sign = -1.0 if j % 2 == 0 else 1.0
        W[:, j] = np.exp(kappa * (np.cos(th - th[j] - sign * np.deg2rad(offset_deg)) - 1.0))
    return np.ascontiguousarray(W * (mean / W.mean()))


def pen_weights(spec="npy", n=64, *, weights_file=None):
    """npy | mat | npy_rotavg | mat_rotavg | analytic | analytic:<offset>,<kappa>,<mean>"""
    if spec in ("npy", "mat"):
        return load_pen(spec, weights_file=weights_file, n=n)
    if spec in ("npy_rotavg", "mat_rotavg"):
        W = load_pen(spec.split("_")[0], weights_file=weights_file, n=n)
        return np.ascontiguousarray(rotation_average(W))
    if weights_file is not None:
        raise ValueError(f"The PEN weight specification {spec!r} does not use a supplied matrix")
    if spec == "analytic":
        return pen_analytic(n)
    if spec.startswith("analytic:"):
        offset, kappa, mean = (float(x) for x in spec.split(":", 1)[1].split(","))
        return pen_analytic(n, offset, kappa, mean)
    raise ValueError(f"未知的 PEN 权重 {spec!r}")


def pen_offsets(W):
    """偶 / 奇 PEN 投射相对自身方向的一阶偏移（度），用于核对方向符号（期望 偶<0、奇>0）。"""
    n = W.shape[0]
    th = theta(n)
    out = {}
    for name, cols in (("even(-v)", range(0, n, 2)), ("odd(+v)", range(1, n, 2))):
        z = sum(np.sum(W[:, j] * np.exp(1j * (th - th[j]))) for j in cols)
        out[name] = float(np.degrees(np.angle(z)))
    return out

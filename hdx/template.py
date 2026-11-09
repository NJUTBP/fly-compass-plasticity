"""教师强制（TF）/ 相位强制（PF）所用的 EPG 模板 bump。

来源：常规 Constant 运行（8 只果蝇 × 4 个起点，600 s）中 t ≥ 10 s 的全部
10 ms EPG 状态；每个状态按其解码相位对齐（Δ = θ_i − ψ̂），在 720 个 0.5° 箱中累加，得到平均剖面。
主模板为对平均剖面拟合的 von Mises B(Δ) = b0 + a·exp(κ(cos Δ − 1))（3 个参数，严格旋转不变）；
敏感性模板为平均剖面本身（表格，周期线性插值）。
"""
import json
from pathlib import Path

import numpy as np

from .params import theta

NBINS = 720
E0_CLIP = 0.85


def bin_centers(nbins=NBINS):
    return -np.pi + 2 * np.pi * (np.arange(nbins) + 0.5) / nbins


def kernel_grid(L=NBINS):
    """内核表格模板的取值点：Δ_l = −π + 2πl/L（见 hdx/kernel_tf.py）。"""
    return -np.pi + 2 * np.pi * np.arange(L) / L


def aligned_profile_accumulate(E_rec, phase, nbins=NBINS):
    """E_rec (N, 64) 与对应相位 phase (N,)（弧度）→ 每个 Δ 箱的 E 之和与样本数。"""
    E = np.asarray(E_rec, dtype=float)
    ph = np.asarray(phase, dtype=float)
    th = theta(E.shape[1])
    d = (th[None, :] - ph[:, None] + np.pi) % (2 * np.pi)
    idx = (np.floor(d / (2 * np.pi) * nbins).astype(np.int64)) % nbins
    sums = np.bincount(idx.ravel(), weights=E.ravel(), minlength=nbins)
    cnt = np.bincount(idx.ravel(), minlength=nbins).astype(float)
    return sums, cnt


def vonmises(x, b0, a, kappa):
    return b0 + a * np.exp(kappa * (np.cos(x) - 1.0))


def _periodic_fill(x, y, ok):
    xs, ys = x[ok], y[ok]
    xx = np.concatenate([xs - 2 * np.pi, xs, xs + 2 * np.pi])
    yy = np.concatenate([ys, ys, ys])
    return np.interp(x, xx, yy)


def harmonic1(x, y):
    """一阶圆谐波幅度 |mean(y·e^{ix})|（等距网格）。"""
    return float(np.abs(np.mean(np.asarray(y) * np.exp(1j * np.asarray(x)))))


def fit_vonmises(x, y):
    from scipy.optimize import curve_fit
    y = np.asarray(y, float)
    p0 = [float(y.min()), float(y.max() - y.min()), 8.0]
    par, _ = curve_fit(vonmises, x, y, p0=p0, bounds=([-1.0, 0.0, 0.1], [1.0, 2.0, 200.0]), maxfev=20000)
    fit = vonmises(x, *par)
    ss = float(np.sum((y - y.mean()) ** 2))
    return dict(b0=float(par[0]), a=float(par[1]), kappa=float(par[2]),
                r2=float(1 - np.sum((y - fit) ** 2) / max(ss, 1e-300)),
                max_abs_dev=float(np.max(np.abs(y - fit))), rms_dev=float(np.sqrt(np.mean((y - fit) ** 2))),
                harmonic1_data=harmonic1(x, y), harmonic1_fit=harmonic1(x, fit),
                peak_data=float(y.max()), peak_fit=float(fit.max()),
                frac_grid_above_E0_fit=float(np.mean(fit > E0_CLIP)))


def build_template(sums, cnt, sources, note=""):
    x = bin_centers(len(sums))
    ok = cnt > 0
    prof = np.full(len(sums), np.nan)
    prof[ok] = sums[ok] / cnt[ok]
    prof = _periodic_fill(x, prof, ok)
    fit = fit_vonmises(x, prof)
    grid = kernel_grid(len(sums))
    tab = np.interp(grid, np.concatenate([x - 2 * np.pi, x, x + 2 * np.pi]), np.concatenate([prof, prof, prof]))
    return dict(kind_primary="vonmises", par=[fit["b0"], fit["a"], fit["kappa"]], fit=fit,
                table_grid="Delta_l = -pi + 2*pi*l/L", table=[float(v) for v in tab],
                profile_centers=[float(v) for v in prof], n_samples=float(cnt.sum()), n_empty_bins=int((~ok).sum()),
                sources=sources, note=note)


def save_template(tpl, path):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_bytes(json.dumps(tpl, ensure_ascii=False, indent=1).encode("utf-8"))


def load_template(path, kind="vonmises"):
    """返回 dict(tf_kind, tf_par, tf_tab, par, kind)；kind = "vonmises"（主）或 "table"（敏感性）。"""
    path = Path(path)
    if not path.exists():
        raise FileNotFoundError(f"模板 {path} 不存在：请先运行 python experiments/mechanistic_controls.py template")
    tpl = json.loads(path.read_bytes().decode("utf-8"))
    if kind == "vonmises":
        return dict(tf_kind=0, tf_par=np.asarray(tpl["par"], float), tf_tab=np.zeros(2), kind=kind, par=tpl["par"])
    if kind == "table":
        return dict(tf_kind=1, tf_par=np.zeros(3), tf_tab=np.asarray(tpl["table"], float), kind=kind, par=tpl["par"])
    raise ValueError(kind)

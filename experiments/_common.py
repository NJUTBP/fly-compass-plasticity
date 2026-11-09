"""实验脚本共用：路径设置、单线程、常用小函数。"""
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from hdx.runner import single_thread  # noqa: E402

single_thread()

import numpy as np  # noqa: E402

from hdx.params import BIN, theta  # noqa: E402


def rms(x):
    x = np.asarray(x, dtype=float)
    return float(np.sqrt(np.mean(x ** 2))) if len(x) else float("nan")


def bin_end_index(T, bin_steps=BIN):
    nb = -(-T // bin_steps)
    return np.minimum(np.arange(nb) * bin_steps + bin_steps - 1, T - 1)


def cue_activity(mu_at_bins, vis_bins, kappa=15.0, n=64):
    """每个 bin 末尾的单线索视觉活动 (nbin, n)，与内核公式相同。"""
    th = theta(n)
    g = np.exp(kappa * np.cos(th[None, :] - np.asarray(mu_at_bins)[:, None])) / np.exp(kappa)
    return g * np.asarray(vis_bins)[:, None]


def speed_labels(v, edges, bin_steps=BIN):
    """按 bin 内平均 |v| 分档：edges=(10, 60) → 0: <10, 1: 10–60, 2: ≥60。"""
    from hdx.signals import bin_means
    s = bin_means(np.abs(v), bin_steps)
    return np.searchsorted(np.asarray(edges, dtype=float), s, side="right").astype(np.int64)


def savefig(fig, path):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(path, dpi=150, bbox_inches="tight")
    print(f"图：{path}")

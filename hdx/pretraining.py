"""Activity-dependent PEN-to-EPG pretraining with a fixed visual map."""
import math
from typing import NamedTuple

import numpy as np

from .params import DT, N_DEFAULT as N, theta
from .weights import ring_profile_to_matrix

DEFAULT_DURATION_S = 5000.0
BLOCK_S = 2500
LIGHT_S = 2000
SNAPSHOT_S = 50
OU_TAU_S = 0.6
OU_SIGMA_LIGHT, OU_SIGMA_DARK = 100, 50

PARAMETERS = dict(
    initial_weight=0.05, initial_activity=0.1, initial_heading_deg=90,
    initial_cue_amplitude=0.3, dark_visual_current=-1.0, dark_cue_activity=0.03, cue_kappa=15,
    recurrent_kernel=(0.6, -0.4, math.pi / 8), visual_kernel=(0, 0.8, math.pi / 4),
    tau_epg_s=0.02, tau_pen_s=0.7, epg_bias=4, pen_bias=-0.5, epg_to_pen=0.8,
    motor_max=1.8, motor_slope=0.1, motor_threshold_deg_s=60,
    learning_rate=0.2, weight_max=0.3, pen_slope=150, pen_threshold=0.64,
    epg_slope=100, epg_threshold=0.82,
)


class PretrainingResult(NamedTuple):
    weights: np.ndarray
    snapshot_times: np.ndarray
    snapshots: np.ndarray


def _ring_kernel(a, b, sigma):
    x = np.arange(-math.pi, math.pi, 2 * math.pi / N)
    exponent = -abs(x) ** 2 / (2 * sigma ** 2)
    return ring_profile_to_matrix(np.array([b + (a - b) * math.exp(e) for e in exponent]))


def _ou_velocity(duration_s, seed, blocks):
    """Generate rounded OU velocities in deg/s, with one column per block."""
    rng = np.random.RandomState(seed)
    n_light = math.ceil(min(LIGHT_S, duration_s) / DT)
    n_dark = math.ceil(max(0, duration_s - LIGHT_S) / DT)
    record_v = np.empty((n_light + n_dark, blocks))
    sqrt_dt = math.sqrt(DT)
    for block in range(blocks):
        # Consecutive draws share a RandomState across blocks, including the last draw of each block.
        v = 0
        for i, normal in enumerate(rng.randn(len(record_v))):
            record_v[i, block] = v
            sigma = OU_SIGMA_LIGHT if i < n_light else OU_SIGMA_DARK
            v = v + (-v * DT / OU_TAU_S + sqrt_dt * sigma * normal)
    return np.round(record_v, decimals=2, out=record_v)


def train_pen(duration=DEFAULT_DURATION_S, seed=0, *, progress=False):
    """Train from uniform weights and return the final matrix and timed snapshots.

    Weights have rows indexed by EPG and columns by PEN. Snapshot times refer
    to the start of the Heun step whose updated weights were recorded.
    """
    if not math.isfinite(duration) or duration <= 0:
        raise ValueError("Training duration must be finite and positive.")

    times = np.arange(0, duration + DT, DT)
    blocks = int(times[-1] // BLOCK_S) + 1
    # A step consumes the current velocity, then reads the next sample.
    record_v = _ou_velocity(min(BLOCK_S, round(duration + 0.001, 10)), seed, blocks)
    p = PARAMETERS
    recurrent = _ring_kernel(*p["recurrent_kernel"])
    visual = _ring_kernel(*p["visual_kernel"])
    weights = np.full((N, N), p["initial_weight"])
    epg = np.full((N, 1), p["initial_activity"])
    pen = np.full((N, 1), p["initial_activity"])
    velocity_input = np.zeros((N, 1))

    directions = theta(N)
    mu = p["initial_heading_deg"] / 180 * math.pi
    kappa = p["cue_kappa"]
    cue_norm = math.exp(kappa)
    cue = np.array([p["initial_cue_amplitude"] * math.exp(kappa * math.cos(x - mu)) / cue_norm
                    for x in directions]).reshape(N, 1)
    cue_by_context = np.empty((N, 2))
    cue_by_context[:, 1] = p["dark_cue_activity"]
    dark_input = np.full((N, 1), p["dark_visual_current"])
    v = 0
    v_count = 0
    snapshot_times, snapshots = [], []

    def increments(epg, pen, weights):
        epg_input = recurrent @ epg + visual_input + weights @ pen + p["epg_bias"]
        epg_input[epg_input < 0] = 0
        pen_input = p["epg_to_pen"] * epg + velocity_input + p["pen_bias"]
        pen_input[pen_input < 0] = 0
        post = p["weight_max"] * (1 / (1 + np.exp(-p["epg_slope"] * (epg - p["epg_threshold"])))) - weights
        pre = 1 / (1 + np.exp(-p["pen_slope"] * (pen.T - p["pen_threshold"])))
        d_epg = DT / p["tau_epg_s"] * (-epg + (1 - epg) * epg_input)
        d_pen = DT / p["tau_pen_s"] * (-pen + (1 - pen) * pen_input)
        d_weights = DT * p["learning_rate"] * pre * post
        return d_epg, d_pen, d_weights

    report_every = max(len(times) // 10, 1)
    motor_max, motor_slope, motor_threshold = (p["motor_max"], p["motor_slope"], p["motor_threshold_deg_s"])
    for step, t in enumerate(times):
        block = int(np.floor(t / BLOCK_S))
        dark = (t - block * BLOCK_S) >= LIGHT_S

        visual_input = dark_input if dark else (-visual @ cue).reshape(N, 1)
        velocity_input[::2] = motor_max / (1 + np.exp(-motor_slope * (-v - motor_threshold)))
        velocity_input[1::2] = motor_max / (1 + np.exp(-motor_slope * (v - motor_threshold)))

        d_epg, d_pen, d_weights = increments(epg, pen, weights)
        d_epg_2, d_pen_2, d_weights_2 = increments(epg + d_epg, pen + d_pen, weights + d_weights)
        epg = epg + 0.5 * (d_epg + d_epg_2)
        pen = pen + 0.5 * (d_pen + d_pen_2)
        weights = weights + (d_weights + d_weights_2) / 2

        if t % SNAPSHOT_S == 0:
            snapshot_times.append(t)
            snapshots.append(weights)

        v_count += 1
        if v_count >= BLOCK_S / DT:
            v_count = 0
        v = record_v[v_count, block]
        v_rad = v / 360 * 2 * np.pi
        mu = mu + v_rad * DT
        # At a block boundary the first light step uses the cue carried over from darkness.
        if not dark:
            cue_by_context[:, 0] = [math.exp(kappa * math.cos(x - mu)) / cue_norm for x in directions]
        cue = cue_by_context[:, int(dark)]

        if progress and ((step + 1) % report_every == 0 or step + 1 == len(times)):
            print(f"  Integrated {step + 1:,}/{len(times):,} steps.", flush=True)

    return PretrainingResult(weights, np.asarray(snapshot_times), np.stack(snapshots))

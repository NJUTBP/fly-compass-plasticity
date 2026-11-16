"""Run independent PEN-to-EPG pretraining and save the learned weights."""
import argparse
import json
import math
import time
from datetime import datetime
from pathlib import Path

from _common import ROOT
import numpy as np

from hdx.pretraining import (BLOCK_S, DEFAULT_DURATION_S, DT, LIGHT_S, N, OU_SIGMA_DARK,
                             OU_SIGMA_LIGHT, OU_TAU_S, PARAMETERS, SNAPSHOT_S, train_pen)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--duration", type=float, default=DEFAULT_DURATION_S,
                        help="Training duration in seconds (default: %(default)g).")
    parser.add_argument("--seed", type=int, default=0, help="OU random seed (default: %(default)d).")
    parser.add_argument("--out-dir", type=Path,
                        help="New output directory (default: outputs/pretraining/<run>).")
    args = parser.parse_args()
    if not math.isfinite(args.duration) or args.duration <= 0:
        parser.error("--duration must be finite and positive.")
    if not 0 <= args.seed < 2**32:
        parser.error("--seed must be between 0 and 4294967295.")

    started = datetime.now().astimezone()
    run_name = f"{started:%Y%m%d-%H%M%S-%f}_seed{args.seed}_{args.duration:g}s"
    out_dir = args.out_dir or ROOT / "outputs" / "pretraining" / run_name
    try:
        out_dir.mkdir(parents=True, exist_ok=False)
    except FileExistsError:
        parser.error(f"Choose a new output directory. {out_dir} already exists.")

    t0 = time.perf_counter()
    print(f"Training for {args.duration:g} s with seed {args.seed}.", flush=True)
    result = train_pen(args.duration, args.seed, progress=True)
    np.save(out_dir / "pen_weights.npy", result.weights)
    np.savez_compressed(out_dir / "weight_snapshots.npz", time_s=result.snapshot_times, weights=result.snapshots)
    metadata = dict(
        duration_s=args.duration, seed=args.seed, neurons_per_population=N, dt_s=DT,
        integrator="Heun", light_s=LIGHT_S, dark_s=BLOCK_S - LIGHT_S, snapshot_interval_s=SNAPSHOT_S,
        ou=dict(tau_s=OU_TAU_S, sigma_light=OU_SIGMA_LIGHT, sigma_dark=OU_SIGMA_DARK,
                rng="numpy.random.RandomState (MT19937)", rounding_decimals=2, velocity_unit="deg/s"),
        parameters=PARAMETERS,
        started=started.isoformat(timespec="seconds"), elapsed_s=round(time.perf_counter() - t0, 3),
    )
    (out_dir / "metadata.json").write_text(json.dumps(metadata, indent=2) + "\n", encoding="utf-8")
    print(f"Saved weights to {out_dir / 'pen_weights.npy'}.")


if __name__ == "__main__":
    main()

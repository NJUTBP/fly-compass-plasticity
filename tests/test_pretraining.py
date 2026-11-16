"""Regression checks for seeded PEN-to-EPG pretraining without behavioral data."""
import sys
from pathlib import Path
from unittest.mock import patch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import numpy as np

from hdx import pretraining


def test_seeded_hebbian_updates():
    result = pretraining.train_pen(duration=2.0, seed=0)
    repeat = pretraining.train_pen(duration=2.0, seed=0)
    np.testing.assert_array_equal(result.weights, repeat.weights)
    np.testing.assert_array_equal(result.snapshots, repeat.snapshots)
    np.testing.assert_array_equal(result.snapshot_times, [0.0])
    np.testing.assert_array_equal(result.snapshots, np.full((1, 64, 64), 0.05))
    assert result.weights.shape == (64, 64), result.weights.shape
    assert np.isfinite(result.weights).all(), "Non-finite weights"
    assert ((result.weights >= 0.0) & (result.weights <= 0.3)).all(), "Weights outside [0, 0.3]"

    # The original implementation shows potentiation, depression, and negligible
    # updates at different connections under the same seeded motion.
    np.testing.assert_allclose(
        result.weights[[0, 61, 46, 63], [0, 2, 2, 63]],
        [0.05000000452584919, 0.050000008628745256, 0.049999998266107695, 0.05],
        rtol=0.0, atol=3e-14,
    )
    return "seeded potentiation and depression match the reference"


def test_light_dark_and_block_boundaries():
    # Shortened phases exercise both transitions at the original integration step.
    with patch.multiple(pretraining, LIGHT_S=1.1, BLOCK_S=1.5):
        velocity = pretraining._ou_velocity(1.5, 0, 2)
        result = pretraining.train_pen(duration=2.1033, seed=0)

    # Legacy samples straddle the diffusion switch and cover both RNG blocks.
    np.testing.assert_array_equal(
        velocity[[0, 1, 5500, 5501], :],
        [[0.0, 0.0], [2.49, -0.43], [-27.79, -75.68], [-28.32, -76.11]],
    )
    np.testing.assert_allclose(
        result.weights[[7, 44, 0], [10, 10, 0]],
        [0.05000000114554755, 0.049999999769791935, 0.050000000021883796],
        rtol=0.0, atol=3e-14,
    )
    return "OU samples and learned weights match across both transitions"


if __name__ == "__main__":
    ok = True
    for name, fn in list(globals().items()):
        if name.startswith("test_") and callable(fn):
            try:
                print(f"PASS {name}: {fn()}")
            except AssertionError as e:
                ok = False
                print(f"FAIL {name}: {e}")
    sys.exit(0 if ok else 1)

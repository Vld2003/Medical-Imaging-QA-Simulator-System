"""Standalone sanity/calibration check for the metrics + interpretation logic.

Runs every simulated case against the synthetic phantom and prints the
resulting metrics and which flags fire. Used to tune the thresholds in
modules/metrics.py against real numbers instead of guessing. Not a pytest
suite - just run it directly:

    python3 test_calibration.py

Expected result: "Normal" comes back clean, and every other case triggers
the one flag it's meant to (Neuniformitate legitimately triggers two -
see README.md).
"""

from __future__ import annotations

import numpy as np

from modules.metrics import calculate_metrics, interpret_metrics
from modules.simulator import CASE_FUNCTIONS, apply_case, create_synthetic_phantom


def main() -> None:
    phantom = create_synthetic_phantom()

    for case in CASE_FUNCTIONS:
        img = apply_case(phantom, case)
        metrics = calculate_metrics(img)
        status, observations, recommendations = interpret_metrics(metrics)

        triggered = [
            obs for obs in observations
            if ("scăzut" in obs or "ridicat" in obs or "detectată" in obs)
        ]

        print(f"\n=== {case} ===")
        for key, value in metrics.items():
            value_str = f"{value:.2f}" if np.isfinite(value) else str(value)
            print(f"  {key}: {value_str}")
        print(f"  -> {len(triggered)} flag(s):")
        for obs in triggered:
            print(f"     - {obs}")


if __name__ == "__main__":
    main()

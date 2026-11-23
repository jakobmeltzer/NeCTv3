from __future__ import annotations

import numpy as np


def acquisition_arrays(config: dict) -> dict[str, np.ndarray]:
    acq = config["acquisition"]
    n = int(acq["num_projections"])
    width = float(acq["exposure_width_rad"])
    starts_tigre = np.arange(n, dtype=np.float64) * width
    stops_tigre = starts_tigre + width
    mid_tigre = starts_tigre + width / 2.0
    timestamps = ((np.arange(n, dtype=np.float64) + 0.5) / n).astype(np.float32)
    # Keep the trajectory unwrapped. The pi shift changes only the angular
    # origin; it must not turn a 2pi-crossing interval into a negative sweep.
    starts_nect = starts_tigre + np.pi
    stops_nect = stops_tigre + np.pi
    return {
        "starts_tigre_unwrapped_rad": starts_tigre,
        "stops_tigre_unwrapped_rad": stops_tigre,
        "midpoints_tigre_unwrapped_rad": mid_tigre,
        "starts_nect_unwrapped_rad": starts_nect,
        "stops_nect_unwrapped_rad": stops_nect,
        "timestamps_normalized": timestamps,
    }


def midpoint_subangles(starts: np.ndarray, stops: np.ndarray, steps: int) -> np.ndarray:
    fractions = (np.arange(steps, dtype=np.float64) + 0.5) / steps
    return starts[:, None] + (stops - starts)[:, None] * fractions[None, :]


def validate_acquisition(config: dict, arrays: dict[str, np.ndarray]) -> dict:
    n = int(config["acquisition"]["num_projections"])
    width = float(config["acquisition"]["exposure_width_rad"])
    starts = arrays["starts_tigre_unwrapped_rad"]; stops = arrays["stops_tigre_unwrapped_rad"]
    if len(starts) != n or not np.all(np.diff(starts) > 0): raise ValueError("Invalid chronological trajectory")
    if not np.allclose(stops - starts, width): raise ValueError("Exposure width is not constant")
    if not np.allclose(starts[1:], stops[:-1]): raise ValueError("Exposure intervals are not contiguous")
    if not np.allclose(arrays["starts_nect_unwrapped_rad"] - starts, np.pi): raise ValueError("TIGRE/NeCT pi mapping failed")
    return {
        "projection_count": n, "revolutions": int(config["acquisition"]["num_revolutions"]),
        "exposure_width_rad": width, "exposure_width_deg": float(np.degrees(width)),
        "chronological": True, "contiguous_intervals": True, "unwrapped_crossings_preserved": True,
        "tigre_to_nect_mapping": "theta_nect_unwrapped=theta_tigre_unwrapped+pi",
        "timestamp_min_max": [float(arrays["timestamps_normalized"][0]), float(arrays["timestamps_normalized"][-1])],
    }

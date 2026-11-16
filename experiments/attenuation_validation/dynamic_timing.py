from __future__ import annotations

import csv
from pathlib import Path

import numpy as np

from .common import write_json


def audit_state_projection_timing(output_dir: Path) -> dict:
    """Audit the existing acquisition mapping without modifying any arrays."""
    gt = output_dir / "ground_truth"
    proj = output_dir / "projections"
    state_times = np.load(gt / "state_times_normalized.npy")
    saturation = np.load(gt / "saturation.npy")
    timestamps = np.load(proj / "timestamps_normalized.npy")
    angles = np.load(proj / "angles_tigre_rad.npy")
    state_indices = np.load(proj / "ground_truth_state_indices.npy")
    if not (len(timestamps) == len(angles) == len(state_indices)):
        raise ValueError("Projection timing arrays have inconsistent lengths")
    if np.any(state_indices < 0) or np.any(state_indices >= len(state_times)):
        raise ValueError("Projection state indices are outside the stored-state range")

    counts = np.bincount(state_indices, minlength=len(state_times))
    states = []
    for index, (state_time, state_saturation, count) in enumerate(zip(state_times, saturation, counts)):
        selected = np.flatnonzero(state_indices == index)
        states.append({
            "state_index": index,
            "state_time_normalized": float(state_time),
            "fluid_saturation": float(state_saturation),
            "projection_count": int(count),
            "first_projection_index": int(selected[0]) if selected.size else None,
            "last_projection_index": int(selected[-1]) if selected.size else None,
            "first_acquisition_time": float(timestamps[selected[0]]) if selected.size else None,
            "last_acquisition_time": float(timestamps[selected[-1]]) if selected.size else None,
            "distinct_angles": int(np.unique(angles[selected]).size) if selected.size else 0,
        })

    final_count = int(counts[-1])
    report = {
        "data_changed": False,
        "projection_count": int(len(timestamps)),
        "stored_state_count": int(len(state_times)),
        "state_lookup": "latest stored state at or before acquisition time",
        "projection_counts_per_state": counts.tolist(),
        "minimum_projection_count_per_state": int(counts.min()),
        "maximum_projection_count_per_state": int(counts.max()),
        "final_state_projection_count": final_count,
        "penultimate_state_projection_count": int(counts[-2]) if len(counts) > 1 else None,
        "final_state_fraction_of_all_projections": float(final_count / len(timestamps)),
        "final_state_only_at_last_event": bool(final_count == 1 and state_indices[-1] == len(state_times) - 1),
        "interpretation": (
            "The exact final invasion state is constrained by only the last projection. "
            "This can contribute to final-saturation underestimation independently of optimization convergence."
            if final_count <= 1 else
            "The final state has multiple acquisition views."
        ),
        "states": states,
    }
    root = output_dir / "timing_diagnostic"
    root.mkdir(parents=True, exist_ok=True)
    write_json(root / "state_projection_timing.json", report)
    with (root / "state_projection_timing.csv").open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(states[0]))
        writer.writeheader(); writer.writerows(states)
    return report

from __future__ import annotations

from ..dynamic_config import dynamic_experiment_config


def continuous_scan_config() -> dict:
    cfg = dynamic_experiment_config(num_projections=360, num_revolutions=12, epochs=30, stored_states=41)
    cfg["experiment"] = "continuous_scan_pilot"
    cfg["geometry"]["nDetector_hw"] = [128, 128]
    cfg["geometry"]["angle_range"] = "unwrapped constant-speed 12 revolutions"
    cfg["acquisition"] = {
        "num_projections": 360,
        "num_revolutions": 12,
        "duration_seconds": 120.0,
        "trajectory": "constant angular velocity; contiguous non-overlapping exposure intervals",
        "exposure_width_rad": 2.0 * 3.141592653589793 * 12 / 360,
        "exposure_width_deg": 12.0,
        "timestamp_definition": "exposure midpoint, (i+0.5)/N",
        "object_during_exposure": "stationary at the exposure-midpoint ground-truth state",
        "reference_quadrature_steps": 32,
        "reference_convergence_steps": 64,
    }
    cfg["dynamic_reconstruction"].update({
        "epochs": 30,
        "continuous_forward_model": "intensity",
        "matched_accumulation_steps": [1, 4],
        "memvstime": True,
        "memvstime_meaning": "time-efficient: K live graphs and one backward pass",
        "expected_forward_evaluation_factor": {"k1": 1, "k4": 4},
    })
    return cfg

from __future__ import annotations

import copy
import numpy as np

from .config import continuous_scan_config


VARIANTS = ("uniform_control", "modified_golden_angle")


def golden_angle_config(variant: str) -> dict:
    if variant not in VARIANTS:
        raise ValueError(f"Unknown acquisition variant: {variant}")
    cfg = copy.deepcopy(continuous_scan_config())
    cfg["experiment"] = f"continuous_scan_golden_angle_{variant}"
    cfg["acquisition"].update({
        "sampling_strategy": variant,
        "projections_per_revolution": 30,
        "nominal_spacing_rad": 2 * np.pi / 30,
        "nominal_spacing_deg": 12.0,
        "exposure_width_rad": np.deg2rad(6.0),
        "exposure_width_deg": 6.0,
        "angular_velocity_rad_s": 2 * np.pi * 12 / 120.0,
        "trajectory": "one unwrapped constant-speed rotation; exposure trigger times may contain gaps",
        "timestamp_definition": "physical exposure midpoint time divided by common scan duration",
    })
    cfg["dynamic_reconstruction"].update({
        "epochs": 90,
        "matched_accumulation_steps": [4],
        "expected_forward_evaluation_factor": 4,
    })
    cfg["comparison"] = {
        "principal": ["uniform_control", "modified_golden_angle"],
        "historical_reference": "continuous_scan_pilot/k4_90epochs",
        "historical_is_matched": False,
    }
    return cfg

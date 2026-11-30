from __future__ import annotations

import copy

from .config import continuous_scan_config


VARIANTS = {
    "k8_30epochs": {"accumulation_steps": 8, "epochs": 30, "purpose": "angular integration sensitivity"},
    "k4_90epochs": {"accumulation_steps": 4, "epochs": 90, "purpose": "training-duration sensitivity"},
}


def sensitivity_config(name: str) -> dict:
    if name not in VARIANTS:
        raise ValueError(f"Unknown sensitivity experiment: {name}")
    cfg = copy.deepcopy(continuous_scan_config())
    variant = VARIANTS[name]
    cfg["experiment"] = f"continuous_scan_{name}"
    cfg["sensitivity_experiment"] = {"name": name, **variant, "fresh_initialization": True}
    cfg["dynamic_reconstruction"]["epochs"] = int(variant["epochs"])
    cfg["dynamic_reconstruction"]["matched_accumulation_steps"] = [int(variant["accumulation_steps"])]
    cfg["dynamic_reconstruction"]["expected_forward_evaluation_factor"] = int(variant["accumulation_steps"])
    return cfg

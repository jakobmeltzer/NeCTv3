from __future__ import annotations

import torch


def combine_continuous_log_projections(
    normalized_log_projections: torch.Tensor,
    projection_range: float | torch.Tensor,
    mode: str = "legacy_log",
) -> torch.Tensor:
    """Combine K instantaneous log projections along axis 0.

    NeCT trains on ``y = (p - p_min) / projection_range``.  Physical
    intensity averaging therefore becomes

        y_fly = -log(mean(exp(-projection_range * y_k))) / projection_range.

    The projection offset cancels analytically. ``legacy_log`` preserves the
    inherited arithmetic mean of log projections for matched comparisons.
    """
    if normalized_log_projections.ndim < 1 or normalized_log_projections.shape[0] < 1:
        raise ValueError("At least one sub-angle projection is required")
    if mode == "legacy_log":
        return normalized_log_projections.mean(dim=0)
    if mode != "intensity":
        raise ValueError(f"Unknown continuous forward model: {mode!r}")
    scale = torch.as_tensor(
        projection_range,
        dtype=normalized_log_projections.dtype,
        device=normalized_log_projections.device,
    )
    if torch.any(scale <= 0):
        raise ValueError("projection_range must be positive for intensity averaging")
    log_mean_transmission = torch.logsumexp(
        -scale * normalized_log_projections, dim=0
    ) - torch.log(torch.as_tensor(normalized_log_projections.shape[0], dtype=scale.dtype, device=scale.device))
    return -log_mean_transmission / scale


def log_projection(
    attenuation: torch.Tensor,
    integration_step_lengths: torch.Tensor,
    max_distance_traveled: float,
    *,
    beta: torch.Tensor | None = None,
    ray_lengths: torch.Tensor | None = None,
) -> torch.Tensor:
    """Integrate attenuation and optionally apply the extended Beer--Lambert term.

    Both lengths are normalized by ``max_distance_traveled``, preserving NeCT's
    original linear integration convention. Consequently, beta is learned with
    respect to squared *normalized* total ray length, not physical length squared.
    """
    normalized_step = integration_step_lengths / max_distance_traveled
    projection = torch.sum(attenuation, dim=1) * normalized_step

    if beta is not None:
        if ray_lengths is None:
            raise ValueError("ray_lengths is required when beta is provided")
        normalized_ray_length = ray_lengths / max_distance_traveled
        projection = projection - beta * normalized_ray_length.square()

    return projection

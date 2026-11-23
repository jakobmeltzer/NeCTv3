from __future__ import annotations

from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

from ..common import write_json
from ..projections import project_with_tigre
from .acquisition import midpoint_subangles
from .projections import intensity_average_log


def _static_config(base: dict) -> dict:
    cfg = {**base, "geometry": dict(base["geometry"]), "volume": dict(base["volume"])}
    cfg["geometry"]["nDetector_hw"] = [64, 64]
    return cfg


def _asymmetric_phantom(config: dict) -> np.ndarray:
    shape = tuple(config["volume"]["shape_zyx"])
    volume = np.zeros(shape, dtype=np.float32)
    volume[8:27, 10:24, 36:55] = 0.020
    volume[38:54, 34:58, 7:20] = 0.010
    volume[25:34, 43:52, 42:50] = 0.016
    return volume


def _analytic_attenuation(points, max_distance: float):
    import torch
    z, y, x = points.unbind(dim=-1)
    mu = torch.zeros_like(z)
    boxes = [
        ((8, 27, 10, 24, 36, 55), .020),
        ((38, 54, 34, 58, 7, 20), .010),
        ((25, 34, 43, 52, 42, 50), .016),
    ]
    for (z0,z1,y0,y1,x0,x1), value in boxes:
        mask = (z >= z0/64) & (z < z1/64) & (y >= y0/64) & (y < y1/64) & (x >= x0/64) & (x < x1/64)
        mu = torch.where(mask, torch.as_tensor(value, device=points.device, dtype=points.dtype), mu)
    mu = torch.where(torch.all(points == 0, dim=-1), torch.zeros_like(mu), mu)
    return mu * max_distance


def _nect_prediction(config: dict, start_tigre: float, stop_tigre: float, steps: int, mode: str = "intensity") -> np.ndarray:
    import torch
    import nect
    from nect.forward_model import combine_continuous_log_projections, log_projection
    geom = config["geometry"]; vol = config["volume"]
    geometry = nect.Geometry(
        mode="cone", DSO=geom["DSO_mm"], DSD=geom["DSD_mm"], nDetector=geom["nDetector_hw"],
        dDetector=geom["dDetector_hw_mm"], nVoxel=vol["shape_zyx"], dVoxel=vol["voxel_size_zyx_mm"],
        offOrigin=geom["offOrigin_zyx_mm"], offDetector=geom["offDetector_hw_mm"], COR=geom["COR_mm"],
        angles=np.asarray([start_tigre + np.pi]), radians=True,
    )
    ppr = 256; pixels = int(np.prod(geom["nDetector_hw"]))
    projector = nect.sampling.Projector(geometry, pixels * ppr, ppr, "cuda:0", uniform_ray_spacing=True)
    subangles = midpoint_subangles(np.asarray([start_tigre]), np.asarray([stop_tigre]), steps)[0] + np.pi
    projector.update(float(subangles[0]), detector_binning=1, points_per_ray=ppr)
    dummy = torch.zeros(pixels, device="cuda:0")
    predictions = []
    for angle in subangles:
        projector.update_angle(float(angle))
        points, _ = projector(0, dummy)
        attenuation = _analytic_attenuation(points, geometry.max_distance_traveled)
        instantaneous = log_projection(attenuation, projector.distances, geometry.max_distance_traveled)
        ordered = torch.empty_like(instantaneous)
        ordered[projector.random_indexes] = instantaneous
        predictions.append(ordered)
    combined = combine_continuous_log_projections(torch.stack(predictions), 1.0, mode=mode)
    return combined.reshape(geom["nDetector_hw"]).float().cpu().numpy()


def _metrics(pred: np.ndarray, ref: np.ndarray) -> dict:
    error = pred.astype(np.float64) - ref.astype(np.float64)
    valid = np.abs(ref) > 1e-5
    return {
        "mae": float(np.mean(np.abs(error))), "rmse": float(np.sqrt(np.mean(error**2))),
        "mean_relative_error_where_reference_gt_1e-5": float(np.mean(np.abs(error[valid]) / np.abs(ref[valid]))) if valid.any() else None,
        "all_finite": bool(np.isfinite(pred).all()),
    }


def run_forward_validation(base_config: dict, output_dir: Path) -> dict:
    config = _static_config(base_config); root = output_dir / "forward_validation"; figures = root / "figures"
    figures.mkdir(parents=True, exist_ok=True)
    phantom = _asymmetric_phantom(config); np.save(root / "asymmetric_phantom.npy", phantom)
    starts = np.radians(np.asarray([7.0, 61.0, 173.0, 354.0])); widths_deg = [0.0, 3.0, 6.0, 12.0]
    kref = 64; results = []
    representative = None
    for width_deg in widths_deg:
        width = np.radians(width_deg); stops = starts + width
        ref_angles = midpoint_subangles(starts, stops, kref)
        reference = []
        for event_angles in ref_angles:
            instant, _ = project_with_tigre(phantom, config, np.mod(event_angles, 2*np.pi).astype(np.float32))
            reference.append(intensity_average_log(instant, axis=0))
        reference = np.asarray(reference)
        for steps in [1, 2, 4, 8]:
            predicted = np.asarray([_nect_prediction(config, a, b, steps) for a, b in zip(starts, stops)])
            metrics = _metrics(predicted, reference)
            results.append({"exposure_width_deg": width_deg, "steps": steps, **metrics})
            if width_deg == 12.0 and steps in [1, 4]:
                np.save(root / f"prediction_width12_k{steps}.npy", predicted)
        if width_deg == 12.0:
            legacy = np.asarray([_nect_prediction(config, a, b, 4, mode="legacy_log") for a, b in zip(starts, stops)])
            results.append({"exposure_width_deg": width_deg, "steps": 4, "mode": "legacy_log", **_metrics(legacy, reference)})
        if width_deg == 12.0:
            np.save(root / "reference_width12_k64.npy", reference); representative = reference
    # Independent formula diagnostic: arithmetic log averaging must differ for
    # nonidentical rays, while K=1 is exactly invariant.
    sample = np.asarray([0.1, 1.2], dtype=np.float64)
    physical = float(-np.log(np.mean(np.exp(-sample)))); legacy = float(sample.mean())
    formula = {"sample_log_projections": sample.tolist(), "intensity_average": physical, "legacy_log_average": legacy, "difference": legacy-physical}
    fig, ax = plt.subplots(figsize=(7,4.5))
    for width in widths_deg:
        subset = [r for r in results if r["exposure_width_deg"] == width]
        ax.plot([r["steps"] for r in subset], [r["mae"] for r in subset], "o-", label=f"{width:g} deg")
    ax.set(xlabel="Midpoint steps K", ylabel="Projection MAE", title="NeCT analytic-field projector vs TIGRE intensity reference", xscale="log"); ax.set_xticks([1,2,4,8], labels=[1,2,4,8]); ax.grid(alpha=.25); ax.legend(); fig.tight_layout(); fig.savefig(figures / "error_vs_k.png", dpi=220); plt.close(fig)
    if representative is not None:
        k1=np.load(root/"prediction_width12_k1.npy"); k4=np.load(root/"prediction_width12_k4.npy")
        fig, axes=plt.subplots(1,3,figsize=(12,4)); vmax=float(np.percentile(representative[0],99))
        for ax,img,title in zip(axes,[representative[0],k1[0],k4[0]],["TIGRE Kref=64","NeCT K=1","NeCT K=4"]): ax.imshow(img,origin="lower",cmap="gray",vmin=0,vmax=vmax); ax.set_title(title)
        fig.tight_layout(); fig.savefig(figures/"representative_projections.png",dpi=220); plt.close(fig)
    constant=np.full(tuple(config["volume"]["shape_zyx"]),.01,dtype=np.float32)
    constant_projection,_=project_with_tigre(constant,config,np.asarray([0],dtype=np.float32))
    center=float(constant_projection[0,constant_projection.shape[1]//2,constant_projection.shape[2]//2])
    constant_check={"center_ray_measured":center,"center_ray_expected":.64,"relative_error":abs(center-.64)/.64}
    report={"reference_quadrature_steps":kref,"phantom":"asymmetric three-box calibrated phantom","results":results,"formula_diagnostic":formula,"constant_field_check":constant_check,"crosses_2pi_tested":True,"zero_width_tested":True,"coordinate_mapping":"NeCT=TIGRE+pi, unwrapped"}
    write_json(root/"validation.json",report); write_json(root/"completed.json",{"validation":str(root/"validation.json")})
    return report

from __future__ import annotations

import hashlib
import shutil
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

from .common import read_json, write_json
from .dynamic_config import dynamic_experiment_config
from .dynamic_projections import acquisition_trajectory


def improved_acquisition_config() -> dict:
    cfg = dynamic_experiment_config(num_projections=720, num_revolutions=24, epochs=90, stored_states=41)
    cfg["experiment"] = "stage3_dynamic_improved_acquisition"
    cfg["geometry"]["nDetector_hw"] = [128, 128]
    cfg["geometry"]["angle_range"] = "24 chronological revolutions with modified golden-angle start offsets"
    cfg["acquisition"].update({
        "sampling": "modified_golden_angle",
        "num_revolutions": 24,
        "projections_per_revolution": 30,
        "modified_golden_angle_definition": "offset_r=(r*phi*delta_theta) mod delta_theta = (r*delta_theta/phi) mod delta_theta",
    })
    return cfg


def _sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def reuse_ground_truth(source: Path, destination: Path, config: dict) -> dict:
    source = source.resolve(); destination = destination.resolve()
    source_cfg = read_json(source / "experiment_config.json")
    for section in ["seed", "volume", "invasion"]:
        if source_cfg[section] != config[section]:
            raise RuntimeError(f"Ground-truth source differs in configuration section {section!r}")
    source_root = source / "ground_truth"; target_root = destination / "ground_truth"
    if not (source_root / "completed.json").exists():
        raise RuntimeError("Source Stage-3 ground truth is not explicitly complete")
    if target_root.exists():
        raise RuntimeError(f"Refusing to overwrite {target_root}")
    shutil.copytree(source_root, target_root, copy_function=shutil.copy2)
    write_json(target_root / "completed.json", {"metadata": str(target_root / "metadata.json")})
    critical = [
        "rock_mask.npy", "pore_mask.npy", "fluid_masks.npy", "material_labels.npy",
        "state_times_normalized.npy", "saturation.npy", "invasion_sequence.npy", "invasion_time_normalized.npy",
    ]
    hashes = {}
    for name in critical:
        before = _sha256(source_root / name); after = _sha256(target_root / name)
        if before != after:
            raise RuntimeError(f"Ground-truth checksum mismatch after copy: {name}")
        hashes[name] = before
    manifest = {
        "source_output_directory": str(source),
        "copy_kind": "independent copy",
        "identical_ground_truth_sha256": hashes,
        "ground_truth_regenerated": False,
    }
    write_json(destination / "ground_truth_reuse_manifest.json", manifest)
    return manifest


def detector_coverage(config: dict, wrapped_angles: np.ndarray) -> dict:
    geom = config["geometry"]; volume = config["volume"]
    half_zyx = np.asarray(volume["shape_zyx"], dtype=np.float64) * np.asarray(volume["voxel_size_zyx_mm"], dtype=np.float64) / 2.0
    corners = np.asarray([[z, y, x] for z in (-half_zyx[0], half_zyx[0]) for y in (-half_zyx[1], half_zyx[1]) for x in (-half_zyx[2], half_zyx[2])])
    detector_half_h = geom["nDetector_hw"][0] * geom["dDetector_hw_mm"][0] / 2.0
    detector_half_w = geom["nDetector_hw"][1] * geom["dDetector_hw_mm"][1] / 2.0
    dso, dsd = float(geom["DSO_mm"]), float(geom["DSD_mm"])
    margins = []
    for angle in wrapped_angles.astype(np.float64):
        c, s = np.cos(angle), np.sin(angle)
        # Rotate world points back into TIGRE's angle-zero frame.
        x0 = c * corners[:, 2] + s * corners[:, 1]
        y0 = -s * corners[:, 2] + c * corners[:, 1]
        magnification = dsd / (dso - x0)
        detector_u = magnification * y0
        detector_v = magnification * corners[:, 0]
        margins.append(min(detector_half_w - np.max(np.abs(detector_u)), detector_half_h - np.max(np.abs(detector_v))))
    margins = np.asarray(margins)
    return {
        "method": "analytical cone projection of all eight volume bounding-box corners at every acquisition angle",
        "detector_active_size_hw_mm": [2 * detector_half_h, 2 * detector_half_w],
        "object_size_zyx_mm": (2 * half_zyx).tolist(),
        "minimum_detector_margin_mm": float(margins.min()),
        "maximum_detector_margin_mm": float(margins.max()),
        "minimum_margin_projection_index": int(np.argmin(margins)),
        "all_corners_covered_at_all_angles": bool(np.all(margins >= 0)),
        "per_projection_minimum_margin_mm": margins.tolist(),
    }


def _nect_geometry_preflight(config: dict, angles: np.ndarray, timestamps: np.ndarray) -> dict:
    """Construct NeCT geometry without sampling rays or touching a GPU."""
    try:
        import nect
    except (ImportError, ModuleNotFoundError) as exc:
        return {"executed": False, "reason": f"NeCT runtime unavailable in this environment: {exc}"}
    geom = config["geometry"]; volume = config["volume"]
    geometry = nect.Geometry(
        mode="cone", DSO=geom["DSO_mm"], DSD=geom["DSD_mm"],
        nDetector=geom["nDetector_hw"], dDetector=geom["dDetector_hw_mm"],
        nVoxel=volume["shape_zyx"], dVoxel=volume["voxel_size_zyx_mm"],
        offOrigin=geom["offOrigin_zyx_mm"], offDetector=geom["offDetector_hw_mm"],
        COR=geom["COR_mm"], angles=angles, timesteps=timestamps, radians=True,
    )
    serialized = geometry.to_dict()
    stored_angles = np.asarray(serialized["angles"], dtype=np.float64)
    stored_times = np.asarray(serialized["timesteps"], dtype=np.float64)
    if not np.allclose(stored_angles, angles) or not np.allclose(stored_times, timestamps):
        raise RuntimeError("NeCT Geometry did not preserve explicit angle/timestamp ordering")
    return {
        "executed": True, "angle_count": int(len(stored_angles)), "timestamp_count": int(len(stored_times)),
        "explicit_nonuniform_angles_preserved": True, "explicit_timestamps_preserved": True,
        "gpu_work_performed": False,
    }


def validate_improved_acquisition(config: dict, output_dir: Path, old_output_dir: Path) -> dict:
    timestamps, wrapped, nect_angles, unwrapped = acquisition_trajectory(config)
    revolutions = int(config["acquisition"]["num_revolutions"]); per_rev = int(config["acquisition"]["projections_per_revolution"])
    matrix = wrapped.astype(np.float64).reshape(revolutions, per_rev)
    delta = 2.0 * np.pi / per_rev; phi = (1.0 + np.sqrt(5.0)) / 2.0
    offsets = matrix[:, 0]
    expected_offsets = np.mod(np.arange(revolutions) * delta / phi, delta)
    within_error = np.angle(np.exp(1j * (np.diff(matrix, axis=1) - delta)))
    offset_error = np.angle(np.exp(1j * (offsets - expected_offsets)))
    corrected_error = np.angle(np.exp(1j * (nect_angles - wrapped - np.pi)))
    rounded_unique = np.unique(np.round(wrapped.astype(np.float64), decimals=10)).size
    checks = {
        "projection_count": int(len(wrapped)), "revolutions": revolutions, "projections_per_revolution": per_rev,
        "delta_theta_rad": delta, "golden_ratio": phi, "golden_offset_rad": delta / phi,
        "maximum_within_revolution_spacing_error_rad": float(np.max(np.abs(within_error))),
        "maximum_revolution_offset_formula_error_rad": float(np.max(np.abs(offset_error))),
        "chronological_unwrapped_strictly_increasing": bool(np.all(np.diff(unwrapped) > 0)),
        "unique_wrapped_angles_at_1e_10_rad": int(rounded_unique),
        "timestamps_unchanged_linspace": bool(np.array_equal(timestamps, np.linspace(0, 1, 720, dtype=np.float32))),
        "maximum_tigre_to_nect_mapping_error_rad": float(np.max(np.abs(corrected_error))),
        "expected_projection_shape_nhw": [720, 128, 128],
        "channel_order": "NHW",
        "training_detector_downsampling_start_end": [1, 1],
        "timestamp_use": "explicit per-projection NeCT timesteps; not inferred from revolution count or angles",
    }
    if checks["projection_count"] != 720 or rounded_unique != 720 or not checks["chronological_unwrapped_strictly_increasing"]:
        raise RuntimeError(f"Invalid modified golden-angle trajectory: {checks}")
    if checks["maximum_within_revolution_spacing_error_rad"] > 2e-6 or checks["maximum_revolution_offset_formula_error_rad"] > 2e-6:
        raise RuntimeError(f"Modified golden-angle formula verification failed: {checks}")
    coverage = detector_coverage(config, wrapped)
    if not coverage["all_corners_covered_at_all_angles"]:
        raise RuntimeError(f"128x128 detector still truncates the volume: {coverage}")

    old_angles = np.load(old_output_dir / "projections" / "angles_tigre_rad.npy")
    old_config = read_json(old_output_dir / "experiment_config.json")
    old_coverage = detector_coverage(old_config, old_angles)
    figures = output_dir / "acquisition_validation" / "figures"; figures.mkdir(parents=True, exist_ok=True)
    fig, axes = plt.subplots(2, 1, figsize=(11, 7), sharex=True)
    axes[0].scatter(np.arange(len(old_angles)), np.degrees(old_angles), s=5); axes[0].set(title="Original: 4 uniform revolutions", ylabel="Wrapped angle (degrees)")
    axes[1].scatter(np.arange(len(wrapped)), np.degrees(wrapped), s=5, color="C1"); axes[1].set(title="Improved: 24 modified golden-offset revolutions", xlabel="Acquisition event", ylabel="Wrapped angle (degrees)")
    for ax in axes: ax.grid(alpha=.2)
    fig.tight_layout(); fig.savefig(figures / "old_vs_modified_golden_angles.png", dpi=220); plt.close(fig)
    margins = np.asarray(coverage["per_projection_minimum_margin_mm"])
    old_margins = np.asarray(old_coverage["per_projection_minimum_margin_mm"])
    fig, ax = plt.subplots(figsize=(9, 4)); ax.plot(old_margins, label="Original 65×65 detector"); ax.plot(margins, label="Improved 128×128 detector"); ax.axhline(0, color="black", ls="--"); ax.set(xlabel="Projection index", ylabel="Minimum detector margin (mm)", title="Analytical detector coverage of all volume corners"); ax.grid(alpha=.2); ax.legend(); fig.tight_layout(); fig.savefig(figures / "detector_coverage_margin.png", dpi=220); plt.close(fig)

    report = {
        "angle_validation": checks,
        "detector_coverage": coverage,
        "original_detector_coverage": old_coverage,
        "data_changed": False,
        "training_compatibility": "NeCT receives one explicit angle and timestamp per projection; no uniform-spacing assumption is used by this experiment runner.",
        "nect_geometry_preflight": _nect_geometry_preflight(config, nect_angles, timestamps),
    }
    write_json(output_dir / "acquisition_validation" / "validation.json", report)
    np.save(output_dir / "acquisition_validation" / "timestamps_normalized.npy", timestamps)
    np.save(output_dir / "acquisition_validation" / "angles_tigre_rad.npy", wrapped)
    np.save(output_dir / "acquisition_validation" / "angles_nect_rad.npy", nect_angles)
    np.save(output_dir / "acquisition_validation" / "angles_unwrapped_rad.npy", unwrapped)
    write_json(output_dir / "acquisition_validation" / "completed.json", {"validation": str(output_dir / "acquisition_validation" / "validation.json")})
    return report

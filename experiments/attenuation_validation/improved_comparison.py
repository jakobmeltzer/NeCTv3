from __future__ import annotations

import csv
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

from .common import read_json, write_json


def _load_run(label: str, root: Path) -> dict:
    metrics_path = root / "evaluation" / "metrics.json"
    series_path = root / "evaluation" / "volumes" / "evaluation_series.npz"
    if not metrics_path.exists() or not series_path.exists():
        raise RuntimeError(f"Comparison baseline {label!r} is incomplete: {root}")
    metrics = read_json(metrics_path)
    series = np.load(series_path)
    times = np.asarray(series["times"], dtype=np.float64)
    correlations = [float(np.corrcoef(rec.astype(np.float64).ravel(), gt.astype(np.float64).ravel())[0, 1]) for rec, gt in zip(series["reconstruction"], series["ground_truth"])]
    if len(metrics["frames"]) != len(times):
        raise RuntimeError(f"Metric/volume time count mismatch for {label}")
    return {
        "label": label, "root": str(root), "metrics": metrics, "times": times, "correlations": correlations,
        "reconstruction": np.asarray(series["reconstruction"]), "ground_truth": np.asarray(series["ground_truth"]),
        "series_path": str(series_path),
    }


def _row(run: dict, index: int) -> dict:
    frame = run["metrics"]["frames"][index]
    return {
        "run": run["label"], "time_normalized": float(run["times"][index]),
        "global_mae_mm_inv": frame["whole_volume"]["mae_mm_inv"],
        "global_rmse_mm_inv": frame["whole_volume"]["rmse_mm_inv"],
        "spatial_correlation": run["correlations"][index],
        "rock_mae_mm_inv": frame["rock"]["mae_mm_inv"],
        "fluid_mae_mm_inv": frame["fluid"].get("mae_mm_inv"),
        "fluid_iou_known_pore": frame["fluid_segmentation_known_pore"]["iou"],
        "fluid_iou_practical_whole_volume": frame["fluid_segmentation_practical_whole_volume"]["iou"],
        "fluid_precision_known_pore": frame["fluid_segmentation_known_pore"]["precision"],
        "fluid_recall_known_pore": frame["fluid_segmentation_known_pore"]["recall"],
        "true_saturation": frame["true_fluid_saturation"],
        "estimated_saturation": frame["estimated_fluid_saturation_known_pore"],
        "saturation_error": frame["saturation_error"],
        "saturation_absolute_error": abs(frame["saturation_error"]),
        "outer_boundary_4_voxel_mae_mm_inv": frame["outer_volume_boundary"]["within_4_voxels"]["mae_mm_inv"],
        "rock_temporal_std_mean_mm_inv": run["metrics"]["stationary_rock_temporal_std_mean_mm_inv"],
    }


def generate_comparison(output_dir: Path, baseline30: Path, baseline90: Path) -> dict:
    runs = [_load_run("stage3_30_epochs", baseline30), _load_run("stage3_90_epochs", baseline90), _load_run("improved_acquisition_90_epochs", output_dir)]
    reference_times = runs[-1]["times"]
    if any(not np.allclose(run["times"], reference_times) for run in runs[:-1]):
        raise RuntimeError("Comparison evaluation times differ")
    rows = [_row(run, index) for run in runs for index in range(len(reference_times))]
    root = output_dir / "comparison"; figures = root / "figures"; figures.mkdir(parents=True, exist_ok=True)
    with (root / "metrics_by_time.csv").open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(rows[0])); writer.writeheader(); writer.writerows(rows)

    metric_names = ["global_mae_mm_inv", "rock_mae_mm_inv", "fluid_mae_mm_inv", "fluid_iou_known_pore", "saturation_error", "saturation_absolute_error", "outer_boundary_4_voxel_mae_mm_inv", "spatial_correlation"]
    intermediate = [i for i, t in enumerate(reference_times) if 0.1 - 1e-6 <= t <= 0.75 + 1e-6]
    endpoints = [0, len(reference_times) - 1]
    summaries = {}
    for run in runs:
        run_rows = [_row(run, i) for i in range(len(reference_times))]
        summaries[run["label"]] = {
            "intermediate_mean_t0.1_to_t0.75": {name: float(np.mean([run_rows[i][name] for i in intermediate if run_rows[i][name] is not None])) for name in metric_names},
            "endpoint_mean_t0_and_t1": {name: float(np.mean([run_rows[i][name] for i in endpoints if run_rows[i][name] is not None])) for name in metric_names},
            "stationary_rock_temporal_std_mean_mm_inv": run["metrics"]["stationary_rock_temporal_std_mean_mm_inv"],
        }
    improved = summaries["improved_acquisition_90_epochs"]
    differences = {}
    for baseline in ["stage3_30_epochs", "stage3_90_epochs"]:
        differences[f"improved_minus_{baseline}"] = {
            group: {name: improved[group][name] - summaries[baseline][group][name] for name in metric_names}
            for group in ["intermediate_mean_t0.1_to_t0.75", "endpoint_mean_t0_and_t1"]
        }
        differences[f"improved_minus_{baseline}"]["stationary_rock_temporal_std_mean_mm_inv"] = improved["stationary_rock_temporal_std_mean_mm_inv"] - summaries[baseline]["stationary_rock_temporal_std_mean_mm_inv"]
    report = {
        "runs": {run["label"]: {"root": run["root"], "evaluation_series": run["series_path"]} for run in runs}, "times_normalized": reference_times.tolist(),
        "summaries": summaries, "differences": differences,
        "interpretation_limitations": [
            "Angular schedule and detector coverage changed together, so their effects are not separately identifiable.",
            "The exact final invasion state still has only one projection; intermediate-time averages are the primary acquisition comparison.",
        ],
    }
    write_json(root / "comparison.json", report)

    def plot_metric(key: str, ylabel: str, filename: str, include_truth: bool = False):
        fig, ax = plt.subplots(figsize=(7.5, 4.7))
        if include_truth:
            ax.plot(reference_times, [r["true_saturation"] for r in rows[-len(reference_times):]], "k-o", label="Ground truth")
        for run in runs:
            run_rows = [_row(run, i) for i in range(len(reference_times))]
            ax.plot(reference_times, [r[key] for r in run_rows], "o-", label=run["label"])
        ax.set(xlabel="Normalized acquisition time", ylabel=ylabel); ax.grid(alpha=.25); ax.legend(); fig.tight_layout(); fig.savefig(figures / filename, dpi=220); plt.close(fig)
    plot_metric("estimated_saturation", "Estimated pore-space fluid saturation", "saturation_comparison.png", include_truth=True)
    plot_metric("fluid_iou_known_pore", "Fluid IoU (known pore mask)", "fluid_iou_comparison.png")
    plot_metric("global_mae_mm_inv", "Whole-volume MAE (mm$^{-1}$)", "global_mae_comparison.png")
    plot_metric("outer_boundary_4_voxel_mae_mm_inv", "Outer ≤4 voxel MAE (mm$^{-1}$)", "outer_boundary_error_comparison.png")

    # Directly matched thesis figure: one physical slice, common attenuation
    # scale, and one symmetric signed-error scale across every run and time.
    gt = runs[-1]["ground_truth"]
    if any(not np.array_equal(run["ground_truth"], gt) for run in runs[:-1]):
        raise RuntimeError("Comparison runs do not contain identical evaluation ground truth")
    z = gt.shape[1] // 2
    all_errors = np.concatenate([(run["reconstruction"] - gt).ravel() for run in runs])
    error_limit = max(0.002, float(np.percentile(np.abs(all_errors), 99)))
    for time_index, time_value in enumerate(reference_times):
        fig, axes = plt.subplots(2, len(runs) + 1, figsize=(4 * (len(runs) + 1), 7.2))
        axes[0, 0].imshow(gt[time_index, z], origin="lower", cmap="gray", vmin=0, vmax=.02)
        axes[0, 0].set_title(f"Ground truth t={time_value:.2f}"); axes[1, 0].axis("off")
        for column, run in enumerate(runs, start=1):
            rec = run["reconstruction"][time_index]
            axes[0, column].imshow(rec[z], origin="lower", cmap="gray", vmin=0, vmax=.02)
            axes[0, column].set_title(run["label"])
            axes[1, column].imshow((rec - gt[time_index])[z], origin="lower", cmap="coolwarm", vmin=-error_limit, vmax=error_limit)
            axes[1, column].set_title("Signed error")
        for ax in axes.ravel():
            if ax.axison: ax.set(xlabel="x voxel", ylabel="y voxel")
        fig.tight_layout(); fig.savefig(figures / f"matched_slices_t{time_index:02d}.png", dpi=190); plt.close(fig)

    zc, yc = gt.shape[1] // 2, gt.shape[2] // 2
    x_mm = np.arange(gt.shape[3]) + .5 - gt.shape[3] / 2
    selected = [0, len(reference_times) // 2, len(reference_times) - 1]
    fig, axes = plt.subplots(len(selected), 1, figsize=(9, 3 * len(selected)), sharex=True)
    for index, ax in zip(selected, np.atleast_1d(axes)):
        ax.step(x_mm, gt[index, zc, yc], where="mid", color="black", lw=2, label="Ground truth")
        for run in runs: ax.plot(x_mm, run["reconstruction"][index, zc, yc], label=run["label"])
        ax.set(ylabel="mm$^{-1}$", title=f"Central attenuation profile, t={reference_times[index]:.2f}"); ax.grid(alpha=.2); ax.legend()
    axes[-1].set_xlabel("x (mm)"); fig.tight_layout(); fig.savefig(figures / "material_attenuation_profiles.png", dpi=220); plt.close(fig)
    write_json(root / "completed.json", {"comparison": str(root / "comparison.json")})
    return report

#!/usr/bin/env python3
from __future__ import annotations

import argparse
import hashlib
import sys
from pathlib import Path

REPOSITORY_ROOT = Path(__file__).resolve().parents[2]
if str(REPOSITORY_ROOT) not in sys.path:
    sys.path.insert(0, str(REPOSITORY_ROOT))

from experiments.attenuation_validation.common import collect_provenance, read_json, set_cpu_seeds, write_json
from experiments.attenuation_validation.improved_acquisition import improved_acquisition_config, reuse_ground_truth
from experiments.attenuation_validation.run_dynamic_experiment import _completed_reconstruction, _require_artifacts

STAGES = ("prepare", "validate", "projections", "reconstruct", "evaluate", "compare")


def _sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Improved Stage-3 dynamic CT acquisition")
    parser.add_argument("--stage", choices=("all", *STAGES), default="all")
    parser.add_argument("--diagnostic-only", action="store_true", help="Copy/verify ground truth and run CPU-only angle/FOV checks")
    parser.add_argument("--output-dir", type=Path, default=REPOSITORY_ROOT / "experiments/attenuation_validation/outputs/stage3_acquisition_improved")
    parser.add_argument("--ground-truth-source", type=Path, default=REPOSITORY_ROOT / "experiments/attenuation_validation/outputs/stage3_dynamic")
    parser.add_argument("--baseline-30", type=Path, default=REPOSITORY_ROOT / "experiments/attenuation_validation/outputs/stage3_dynamic")
    parser.add_argument("--baseline-90", type=Path, default=REPOSITORY_ROOT / "experiments/attenuation_validation/outputs/stage3_dynamic_90epochs")
    parser.add_argument("--force", action="store_true", help="Regenerate only a selected safe, non-training stage")
    return parser.parse_args()


def main() -> int:
    args = parse_args()
    output = args.output_dir.resolve(); source = args.ground_truth_source.resolve()
    output.mkdir(parents=True, exist_ok=True)
    config = improved_acquisition_config(); config_path = output / "experiment_config.json"
    if config_path.exists() and read_json(config_path) != config:
        raise SystemExit(f"Existing configuration differs; choose another output directory: {config_path}")
    if not config_path.exists(): write_json(config_path, config)
    if not (output / "provenance.json").exists(): write_json(output / "provenance.json", collect_provenance(REPOSITORY_ROOT))
    set_cpu_seeds(int(config["seed"]))
    stages = ("prepare", "validate") if args.diagnostic_only else (STAGES if args.stage == "all" else (args.stage,))
    print(f"Improved acquisition output: {output}\nSelected stages: {', '.join(stages)}", flush=True)

    if args.force and "prepare" in stages and (output / "projections" / "completed.json").exists():
        raise SystemExit("Refusing to replace ground truth beneath projections; use a new output directory.")
    if args.force and "projections" in stages and (output / "reconstruction" / "completed_run.json").exists():
        raise SystemExit("Refusing to replace projections beneath reconstruction; use a new output directory.")

    if "prepare" in stages:
        marker = output / "ground_truth" / "completed.json"
        if marker.exists():
            _require_artifacts([output / "ground_truth" / name for name in ["rock_mask.npy", "pore_mask.npy", "fluid_masks.npy", "material_labels.npy", "state_times_normalized.npy", "saturation.npy"]], "ground truth")
            print("[prepare] Reusing the verified independent ground-truth copy.", flush=True)
        else:
            manifest = reuse_ground_truth(source, output, config)
            print(f"[prepare] Copied exact ground truth from {manifest['source_output_directory']}", flush=True)

    if "validate" in stages:
        if not (output / "ground_truth" / "completed.json").exists(): raise SystemExit("Run --stage prepare first")
        from experiments.attenuation_validation.improved_acquisition import validate_improved_acquisition
        report = validate_improved_acquisition(config, output, args.baseline_30.resolve())
        print(f"[validate] minimum new detector margin={report['detector_coverage']['minimum_detector_margin_mm']:.3f} mm", flush=True)

    if "projections" in stages:
        if not (output / "acquisition_validation" / "completed.json").exists(): raise SystemExit("Run --stage validate first")
        marker = output / "projections" / "completed.json"
        if marker.exists() and not args.force:
            print("[projections] Reusing completed improved projections.", flush=True)
        else:
            from experiments.attenuation_validation.dynamic_projections import generate_dynamic_projections
            report = generate_dynamic_projections(config, output)
            print(f"[projections] generated {report['shape_nhw']}", flush=True)
        projection_validation = read_json(output / "projections" / "validation.json")
        if projection_validation["shape_nhw"] != [720, 128, 128] or projection_validation["array_order"].lower() != "nhw":
            raise RuntimeError(f"Projection/channel shape validation failed: {projection_validation}")
        from experiments.attenuation_validation.dynamic_timing import audit_state_projection_timing
        timing = audit_state_projection_timing(output)
        expected = [18] * 39 + [17, 1]
        if timing["projection_counts_per_state"] != expected:
            raise RuntimeError(f"Unexpected unchanged timing assignment: {timing['projection_counts_per_state']}")
        write_json(output / "projections" / "timing_audit.json", timing)
        scientific_files = [
            output / "experiment_config.json", output / "ground_truth_reuse_manifest.json",
            output / "projections" / "projections_physical.npy", output / "projections" / "timestamps_normalized.npy",
            output / "projections" / "angles_tigre_rad.npy", output / "projections" / "angles_nect_rad.npy",
            output / "projections" / "angles_unwrapped_rad.npy", output / "projections" / "ground_truth_state_indices.npy",
        ]
        write_json(output / "reproducibility_manifest.json", {
            "experiment": config["experiment"],
            "fresh_reconstruction_required": True,
            "previous_outputs_modified": False,
            "sha256": {str(path.relative_to(output)): _sha256(path) for path in scientific_files},
            "provenance": str(output / "provenance.json"),
        })
        print("[timing] unchanged counts: states 0-38=18, state 39=17, final state=1", flush=True)

    if "reconstruct" in stages:
        if not (output / "projections" / "completed.json").exists(): raise SystemExit("Run --stage projections first")
        model_dir = _completed_reconstruction(output, config)
        if model_dir is None:
            from experiments.attenuation_validation.dynamic_reconstruction import resume_dynamic_reconstruction, run_dynamic_reconstruction
            checkpoints = sorted((output / "reconstruction").glob("**/model/checkpoints/last.ckpt"), key=lambda p: p.stat().st_mtime, reverse=True)
            if checkpoints:
                model_dir = checkpoints[0].parent.parent
                print(f"[reconstruct] Resuming in-run checkpoint {model_dir}", flush=True)
                resume_dynamic_reconstruction(config, output, model_dir)
            else:
                print("[reconstruct] Starting fresh 90-epoch MixedCubes run.", flush=True)
                run_dynamic_reconstruction(config, output)
            model_dir = _completed_reconstruction(output, config)
            if model_dir is None: raise RuntimeError("Reconstruction returned without a valid completion marker")
        else: print(f"[reconstruct] Reusing completed model {model_dir}", flush=True)

    if "evaluate" in stages:
        model_dir = _completed_reconstruction(output, config)
        if model_dir is None: raise SystemExit("Evaluation requires the completed improved reconstruction")
        marker = output / "evaluation" / "completed.json"
        if marker.exists() and not args.force: print("[evaluate] Reusing completed evaluation.", flush=True)
        else:
            from experiments.attenuation_validation.dynamic_evaluation import evaluate_dynamic
            report = evaluate_dynamic(output, model_dir, config)
            print(f"[evaluate] final MAE={report['frames'][-1]['whole_volume']['mae_mm_inv']:.6g}", flush=True)

    if "compare" in stages:
        if not (output / "evaluation" / "completed.json").exists(): raise SystemExit("Run --stage evaluate first")
        from experiments.attenuation_validation.improved_comparison import generate_comparison
        report = generate_comparison(output, args.baseline_30.resolve(), args.baseline_90.resolve())
        print(f"[compare] compared {len(report['runs'])} independent runs", flush=True)

    print("Selected improved-acquisition stages completed successfully.", flush=True)
    return 0


if __name__ == "__main__": raise SystemExit(main())

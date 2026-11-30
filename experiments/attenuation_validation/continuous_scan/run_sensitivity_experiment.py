#!/usr/bin/env python3
from __future__ import annotations

import argparse
import hashlib
import os
import sys
from pathlib import Path

REPOSITORY_ROOT=Path(__file__).resolve().parents[3]
if str(REPOSITORY_ROOT) not in sys.path:sys.path.insert(0,str(REPOSITORY_ROOT))

from experiments.attenuation_validation.common import collect_provenance,read_json,set_cpu_seeds,write_json
from experiments.attenuation_validation.continuous_scan.sensitivity_config import VARIANTS,sensitivity_config


def _sha256(path:Path)->str:
    digest=hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda:handle.read(1024*1024),b""):digest.update(chunk)
    return digest.hexdigest()


def parse_args():
    p=argparse.ArgumentParser(description="Run one continuous-scan sensitivity experiment")
    p.add_argument("--experiment",required=True,choices=tuple(VARIANTS))
    p.add_argument("--pilot-dir",type=Path,default=REPOSITORY_ROOT/"experiments/attenuation_validation/outputs/continuous_scan_pilot")
    p.add_argument("--stage",choices=("all","train","evaluate","compare"),default="all")
    p.add_argument("--force-evaluation",action="store_true")
    return p.parse_args()


def _validate_and_link_inputs(pilot:Path,variant:Path,config:dict)->None:
    required=[pilot/"experiment_config.json",pilot/"ground_truth"/"completed.json",pilot/"projections"/"completed.json",pilot/"projections"/"projections_physical.npy",pilot/"projections"/"starts_nect_unwrapped_rad.npy",pilot/"projections"/"timestamps_normalized.npy"]
    missing=[str(p) for p in required if not p.exists()]
    if missing:raise RuntimeError(f"Completed pilot inputs are missing: {missing}")
    baseline=read_json(pilot/"experiment_config.json")
    for section in ["seed","volume","geometry","acquisition","invasion","evaluation"]:
        if baseline[section]!=config[section]:raise RuntimeError(f"Sensitivity configuration changed shared section {section!r}")
    for steps in [1,4]:
        marker_path=pilot/"reconstruction"/f"k{steps}"/"completed.json"
        if not marker_path.exists():raise RuntimeError(f"Completed K={steps} baseline marker is missing")
        marker=read_json(marker_path)
        if marker.get("continuous_forward_model")!="intensity":raise RuntimeError(f"K={steps} baseline used an incompatible forward model")
        if int(marker.get("epochs",-1))!=30:raise RuntimeError(f"K={steps} baseline is not the expected 30-epoch run")
    for name in ["ground_truth","projections"]:
        link=variant/name
        if not link.exists():os.symlink(os.path.relpath(pilot/name,variant),link,target_is_directory=True)
    critical=[pilot/"projections"/"projections_physical.npy",pilot/"projections"/"starts_tigre_unwrapped_rad.npy",pilot/"projections"/"stops_tigre_unwrapped_rad.npy",pilot/"projections"/"starts_nect_unwrapped_rad.npy",pilot/"projections"/"timestamps_normalized.npy",pilot/"projections"/"ground_truth_state_indices.npy",pilot/"ground_truth"/"fluid_masks.npy",pilot/"ground_truth"/"rock_mask.npy"]
    hashes={str(path.relative_to(pilot)):_sha256(path) for path in critical}
    manifest_path=variant/"reused_dataset_manifest.json"
    manifest={"pilot_directory":str(pilot),"phantom_regenerated":False,"projections_regenerated":False,"reuse_method":"read-only relative symlinks","sha256":hashes}
    if manifest_path.exists() and read_json(manifest_path)!=manifest:raise RuntimeError("Existing reused dataset manifest differs")
    if not manifest_path.exists():write_json(manifest_path,manifest)


def main()->int:
    args=parse_args();pilot=args.pilot_dir.resolve();variant=pilot/args.experiment;variant.mkdir(parents=True,exist_ok=True);config=sensitivity_config(args.experiment);config_path=variant/"experiment_config.json"
    if config_path.exists() and read_json(config_path)!=config:raise SystemExit(f"Existing configuration differs: {config_path}")
    if not config_path.exists():write_json(config_path,config)
    if not (variant/"provenance.json").exists():write_json(variant/"provenance.json",collect_provenance(REPOSITORY_ROOT))
    _validate_and_link_inputs(pilot,variant,config);set_cpu_seeds(int(config["seed"]));steps=int(config["sensitivity_experiment"]["accumulation_steps"]);epochs=int(config["sensitivity_experiment"]["epochs"])
    print(f"Sensitivity experiment {args.experiment}: K={steps}, epochs={epochs}\nOutput: {variant}",flush=True)
    if args.stage in ["all","train"]:
        from experiments.attenuation_validation.continuous_scan.sensitivity_reconstruction import completed_model,resume_own_run,run_fresh
        model=completed_model(variant,epochs)
        if model is None:
            checkpoints=sorted((variant/"reconstruction").glob("**/model/checkpoints/last.ckpt"),key=lambda p:p.stat().st_mtime,reverse=True)
            model=resume_own_run(config,variant,checkpoints[0].parent.parent) if checkpoints else run_fresh(config,pilot,variant)
        print(f"[train] completed model: {model}",flush=True)
    if args.stage in ["all","evaluate"]:
        from experiments.attenuation_validation.continuous_scan.sensitivity_reconstruction import completed_model
        model=completed_model(variant,epochs)
        if model is None:raise SystemExit("Evaluation requires a completed sensitivity model")
        marker=variant/"evaluation"/"completed.json"
        if not marker.exists() or args.force_evaluation:
            from experiments.attenuation_validation.dynamic_evaluation import evaluate_dynamic
            evaluate_dynamic(variant,model,config)
        print("[evaluate] complete",flush=True)
    if args.stage in ["all","compare"]:
        from experiments.attenuation_validation.continuous_scan.sensitivity_comparison import generate_comparison
        report=generate_comparison(pilot)
        if report["complete"]:print("[compare] all four runs compared",flush=True)
        else:print("[compare] pending the other sensitivity run; this is not an error",flush=True)
    return 0


if __name__=="__main__":raise SystemExit(main())

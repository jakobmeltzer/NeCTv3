#!/usr/bin/env python3
from __future__ import annotations

import argparse,os,sys
from pathlib import Path

ROOT=Path(__file__).resolve().parents[3]
if str(ROOT) not in sys.path:sys.path.insert(0,str(ROOT))
from experiments.attenuation_validation.common import collect_provenance,read_json,set_cpu_seeds,write_json
from experiments.attenuation_validation.continuous_scan.golden_angle_config import VARIANTS,golden_angle_config


def args_parser():
    p=argparse.ArgumentParser();p.add_argument("--variant",required=True,choices=VARIANTS);p.add_argument("--stage",choices=("all","validate","project","train","evaluate","compare"),default="all");p.add_argument("--output-root",type=Path,default=ROOT/"experiments/attenuation_validation/outputs/continuous_scan_golden_angle");p.add_argument("--pilot-dir",type=Path,default=ROOT/"experiments/attenuation_validation/outputs/continuous_scan_pilot");p.add_argument("--force-evaluation",action="store_true");return p.parse_args()


def main()->int:
    args=args_parser();root=args.output_root.resolve();out=root/args.variant;pilot=args.pilot_dir.resolve();out.mkdir(parents=True,exist_ok=True);config=golden_angle_config(args.variant);cfg=out/"experiment_config.json"
    if cfg.exists() and read_json(cfg)!=config:raise SystemExit(f"Existing configuration differs: {cfg}")
    if not cfg.exists():write_json(cfg,config)
    if not (out/"provenance.json").exists():write_json(out/"provenance.json",collect_provenance(ROOT))
    source=pilot/"ground_truth";link=out/"ground_truth"
    if not (source/"completed.json").exists():raise RuntimeError(f"Completed pilot ground truth is missing: {source}")
    if not link.exists():os.symlink(os.path.relpath(source,out),link,target_is_directory=True)
    set_cpu_seeds(int(config["seed"]));stage=args.stage
    if stage in ("all","validate"):
        from experiments.attenuation_validation.continuous_scan.golden_angle_acquisition import save_schedule
        print(save_schedule(config,out),flush=True)
    if stage in ("all","project") and not (out/"projections"/"completed.json").exists():
        from experiments.attenuation_validation.continuous_scan.golden_angle_projections import generate_projections
        generate_projections(config,out)
    if stage in ("all","train"):
        from experiments.attenuation_validation.continuous_scan.golden_angle_reconstruction import completed_model,resume,run_fresh
        model=completed_model(out)
        if model is None:
            ckpts=sorted((out/"reconstruction").glob("**/model/checkpoints/last.ckpt"),key=lambda p:p.stat().st_mtime,reverse=True);model=resume(config,out,ckpts[0].parent.parent) if ckpts else run_fresh(config,out)
        print(f"Model: {model}",flush=True)
    if stage in ("all","evaluate"):
        from experiments.attenuation_validation.continuous_scan.golden_angle_reconstruction import completed_model
        model=completed_model(out)
        if model is None:raise RuntimeError("Evaluation requires a completed reconstruction")
        if args.force_evaluation or not (out/"evaluation"/"completed.json").exists():
            from experiments.attenuation_validation.dynamic_evaluation import evaluate_dynamic
            evaluate_dynamic(out,model,config)
    if stage in ("all","compare"):
        from experiments.attenuation_validation.continuous_scan.golden_angle_comparison import generate_comparison
        report=generate_comparison(root,pilot/"k4_90epochs");print("Comparison complete" if report["complete"] else "Comparison pending the other run",flush=True)
    return 0
if __name__=="__main__":raise SystemExit(main())

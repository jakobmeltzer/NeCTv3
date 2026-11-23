#!/usr/bin/env python3
from __future__ import annotations

import argparse
import sys
from pathlib import Path

REPOSITORY_ROOT=Path(__file__).resolve().parents[3]
if str(REPOSITORY_ROOT) not in sys.path: sys.path.insert(0,str(REPOSITORY_ROOT))

from experiments.attenuation_validation.common import collect_provenance,read_json,set_cpu_seeds,write_json
from experiments.attenuation_validation.continuous_scan.config import continuous_scan_config

STAGES=("audit","forward","prepare","projections","reconstruct-k1","reconstruct-k4","evaluate","compare")


def args_parser():
    p=argparse.ArgumentParser(description="Continuous-scanning validation and dynamic pilot")
    p.add_argument("--stage",choices=("all",*STAGES),default="all")
    p.add_argument("--output-dir",type=Path,default=REPOSITORY_ROOT/"experiments/attenuation_validation/outputs/continuous_scan_pilot")
    p.add_argument("--ground-truth-source",type=Path,default=REPOSITORY_ROOT/"experiments/attenuation_validation/outputs/stage3_acquisition_improved")
    p.add_argument("--force",action="store_true")
    return p.parse_args()


def _stage_a_passed(report:dict)->bool:
    intensity=[r for r in report["results"] if r.get("mode","intensity")=="intensity"]
    zero=[r for r in intensity if r["exposure_width_deg"]==0.0]
    wide={r["steps"]:r for r in intensity if r["exposure_width_deg"]==12.0}
    return all(r["all_finite"] for r in intensity) and max(r["mae"] for r in zero)<5e-3 and wide[4]["mae"]<=1.10*wide[1]["mae"]


def main()->int:
    args=args_parser();output=args.output_dir.resolve();output.mkdir(parents=True,exist_ok=True);config=continuous_scan_config();cfgpath=output/"experiment_config.json"
    if cfgpath.exists() and read_json(cfgpath)!=config: raise SystemExit("Existing continuous-scan configuration differs; use another output directory")
    if not cfgpath.exists():write_json(cfgpath,config)
    if not (output/"provenance.json").exists():write_json(output/"provenance.json",collect_provenance(REPOSITORY_ROOT))
    set_cpu_seeds(int(config["seed"]));stages=STAGES if args.stage=="all" else (args.stage,)
    print(f"Continuous-scan output: {output}\nStages: {', '.join(stages)}",flush=True)
    if "audit" in stages:
        audit=Path(__file__).with_name("AUDIT.md");write_json(output/"audit_completed.json",{"audit":str(audit),"confirmed_discrepancy":"legacy arithmetic mean of log projections","corrected_mode":"intensity","legacy_preserved":True});print("[audit] confirmed and documented",flush=True)
    if "forward" in stages:
        marker=output/"forward_validation"/"completed.json"
        if marker.exists() and not args.force:report=read_json(output/"forward_validation"/"validation.json")
        else:
            from experiments.attenuation_validation.continuous_scan.forward_validation import run_forward_validation
            report=run_forward_validation(config,output)
        passed=_stage_a_passed(report);write_json(output/"forward_validation"/"gate.json",{"passed":passed,"criteria":"finite; zero-width MAE < 0.005; K4 12-degree MAE <= 1.10*K1 MAE"})
        if not passed:raise SystemExit("Stage A numerical gate failed; stopping before dynamic reconstruction")
        print("[forward] Stage A gate passed",flush=True)
    if "prepare" in stages:
        marker=output/"ground_truth"/"completed.json"
        if not marker.exists():
            from experiments.attenuation_validation.improved_acquisition import reuse_ground_truth
            reuse_ground_truth(args.ground_truth_source.resolve(),output,config)
        print("[prepare] exact Stage-3 ground truth reused",flush=True)
    if "projections" in stages:
        if not (output/"ground_truth"/"completed.json").exists():raise SystemExit("Run prepare first")
        marker=output/"projections"/"completed.json"
        if marker.exists() and not args.force:report=read_json(output/"projections"/"validation.json")
        else:
            from experiments.attenuation_validation.continuous_scan.projections import generate_pilot_projections
            report=generate_pilot_projections(config,output)
        print(f"[projections] {report['shape_nhw']}, sweep={report['exposure_width_deg']} deg",flush=True)
    from experiments.attenuation_validation.continuous_scan.reconstruction import completed_model
    for steps in [1,4]:
        if f"reconstruct-k{steps}" in stages:
            if not (output/"forward_validation"/"gate.json").exists() or not read_json(output/"forward_validation"/"gate.json")["passed"]:raise SystemExit("Passing Stage A gate required")
            if not (output/"projections"/"completed.json").exists():raise SystemExit("Pilot projections missing")
            model=completed_model(output,steps,int(config["dynamic_reconstruction"]["epochs"]))
            if model is None:
                from experiments.attenuation_validation.continuous_scan.reconstruction import resume_reconstruction,run_reconstruction
                checkpoints=sorted((output/"reconstruction"/f"k{steps}").glob("**/model/checkpoints/last.ckpt"),key=lambda p:p.stat().st_mtime,reverse=True)
                model=resume_reconstruction(config,output,steps,checkpoints[0].parent.parent) if checkpoints else run_reconstruction(config,output,steps)
            print(f"[reconstruct K={steps}] {model}",flush=True)
    if "evaluate" in stages:
        from experiments.attenuation_validation.continuous_scan.evaluation import evaluate_run
        for steps in [1,4]:
            model=completed_model(output,steps,int(config["dynamic_reconstruction"]["epochs"]))
            if model is None:raise SystemExit(f"Completed K={steps} model missing")
            marker=output/"runs"/f"k{steps}"/"evaluation"/"completed.json"
            if not marker.exists() or args.force:evaluate_run(output,model,config,steps)
        print("[evaluate] K=1 and K=4 complete",flush=True)
    if "compare" in stages:
        from experiments.attenuation_validation.continuous_scan.evaluation import compare_runs
        compare_runs(output);print("[compare] matched comparison complete",flush=True)
    print("Selected continuous-scan stages completed.",flush=True);return 0


if __name__=="__main__":raise SystemExit(main())

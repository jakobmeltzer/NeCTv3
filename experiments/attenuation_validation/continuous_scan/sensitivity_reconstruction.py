from __future__ import annotations

import re
from pathlib import Path

import numpy as np

from ..common import read_json, write_json


def _checkpoint_epoch(path: Path) -> int:
    import torch
    try: state = torch.load(path, map_location="cpu", weights_only=False)
    except TypeError: state = torch.load(path, map_location="cpu")
    return int(state.get("epoch", -1))


def completed_model(variant_dir: Path, epochs: int) -> Path | None:
    marker = variant_dir / "reconstruction" / "completed.json"
    if not marker.exists(): return None
    data = read_json(marker); checkpoint = Path(data["checkpoint"])
    if not checkpoint.exists() or _checkpoint_epoch(checkpoint) < epochs:
        raise RuntimeError(f"Inconsistent completion marker: {marker}")
    return Path(data["model_directory"])


def _training_history(model_dir: Path) -> dict:
    path = model_dir / "epoch_losses.txt"; rows = []
    if path.exists():
        pattern = re.compile(r"epoch=(\d+), avg_loss=([^,]+), time=([0-9.]+)s(?:, lr=([^,]+))?")
        for line in path.read_text(encoding="utf-8").splitlines():
            match = pattern.search(line)
            if match:
                rows.append({"epoch": int(match.group(1)), "average_projection_loss": float(match.group(2)), "elapsed_seconds": float(match.group(3)), "learning_rate": float(match.group(4)) if match.group(4) else None})
    return {"source": str(path), "epochs": rows}


def _write_completion(config: dict, variant_dir: Path, run_dir: Path) -> Path:
    model_dir = run_dir / "model"; checkpoint = model_dir / "checkpoints" / "last.ckpt"
    epochs = int(config["dynamic_reconstruction"]["epochs"]); steps = int(config["sensitivity_experiment"]["accumulation_steps"])
    if not checkpoint.exists() or _checkpoint_epoch(checkpoint) < epochs: raise RuntimeError("Sensitivity checkpoint is incomplete")
    history = _training_history(model_dir); write_json(variant_dir / "training_history.json", history)
    vram_path = model_dir / "vram.txt"
    write_json(variant_dir / "reconstruction" / "completed.json", {
        "experiment": config["sensitivity_experiment"]["name"], "accumulation_steps": steps, "epochs": epochs,
        "continuous_forward_model": "intensity", "fresh_initialization": True,
        "run_directory": str(run_dir), "model_directory": str(model_dir), "checkpoint": str(checkpoint),
        "checkpoint_epoch": _checkpoint_epoch(checkpoint), "training_history": str(variant_dir / "training_history.json"),
        "vram_statistics": str(vram_path) if vram_path.exists() else None,
    })
    return model_dir


def run_fresh(config: dict, pilot_dir: Path, variant_dir: Path) -> Path:
    import nect
    from nect.config import get_dynamic_cfg
    geom=config["geometry"]; vol=config["volume"]; rcfg=config["dynamic_reconstruction"]; variant=config["sensitivity_experiment"]
    starts=np.load(pilot_dir/"projections"/"starts_nect_unwrapped_rad.npy");times=np.load(pilot_dir/"projections"/"timestamps_normalized.npy")
    geometry=nect.Geometry(mode="cone",DSO=geom["DSO_mm"],DSD=geom["DSD_mm"],nDetector=geom["nDetector_hw"],dDetector=geom["dDetector_hw_mm"],nVoxel=vol["shape_zyx"],dVoxel=vol["voxel_size_zyx_mm"],offOrigin=geom["offOrigin_zyx_mm"],offDetector=geom["offDetector_hw_mm"],COR=geom["COR_mm"],angles=starts,timesteps=times,radians=True)
    epochs=int(variant["epochs"]);steps=int(variant["accumulation_steps"]);root=(variant_dir/"reconstruction").resolve();root.mkdir(parents=True,exist_ok=True)
    override={"epochs":epochs,"loss":rcfg["loss"],"batch_per_proj":rcfg["batch_per_proj"],"points_per_batch":rcfg["points_per_batch"],"points_per_ray":{"start":rcfg["points_per_ray"],"end":rcfg["points_per_ray"],"update_interval":1000,"linear":True},"downsampling_detector":{"start":1,"end":1,"update_interval":1000},"checkpoint_interval":float(rcfg["checkpoint_interval_seconds"]),"checkpoint_epoch":5,"image_interval":-1,"add_poisson":False,"use_extended_forward_model":False,"save_volume":False,"tv":0.0,"tv_temporal":0.0,"tv_spatial":0.0,"continous_scanning":True,"accumulation_steps":steps,"continuous_forward_model":"intensity"}
    defaults=get_dynamic_cfg("mixedcubes");base_lr=float(defaults["base_lr"])/2;configured_lrf=defaults["lr_scheduler"]["lrf"];lrf=max(1e-2,min(.5,1/(epochs*.1))) if configured_lrf=="auto" else float(configured_lrf)
    write_json(variant_dir/"scheduler_plan.json",{"fresh_training_run":True,"resumed_from_30_epoch_baseline":False,"scheduler":"CosineAnnealingLR","epochs":epochs,"projections_per_epoch":len(starts),"t_max_optimizer_steps":epochs*len(starts),"base_lr_after_high_quality_adjustment":base_lr,"warmup_steps":500,"warmup_type":defaults["warmup"].get("otype","exponential"),"configured_warmup_lr0":defaults["warmup"]["lr0"],"warmup_implementation_note":"NeCT's current linear lambda starts at zero and rises by (1-lr0)/500 per step; lr0 is not used as a nonzero intercept.","configured_lrf":configured_lrf,"resolved_lrf":lrf,"eta_min":base_lr*lrf,"note":"Epoch-end realized learning rates are written to training_history.json."})
    write_json(variant_dir/"resolved_training_config.json",{"only_intended_change_from_k4_30":"K" if epochs==30 else "epochs and schedule duration","memvstime":True,"trainer":"ContinousScanningTrainerMem (time-efficient, K live graphs)","config_override":override})
    result=nect.reconstruct_continious_scan(geometry=geometry,projections=(pilot_dir/"projections"/"projections_physical.npy").resolve(),mode="dynamic",angles=starts,timesteps=times,radians=True,quality="high",niter=epochs,verbose=True,enc_arc="mixedcubes",exp_name=str(root),channel_order="NHW",config_override=override,save_ckpt=True,memvstime=True)
    if not isinstance(result,tuple) or len(result)!=2:raise RuntimeError(f"Unexpected reconstruction result: {result!r}")
    return _write_completion(config,variant_dir,Path(result[1]).resolve())


def resume_own_run(config: dict, variant_dir: Path, model_dir: Path) -> Path:
    from nect.config import get_cfg
    from nect.trainers.continous_scanning_trainer_mem import ContinousScanningTrainerMem
    cfg=get_cfg(model_dir/"config.yaml")
    trainer=ContinousScanningTrainerMem(config=cfg,checkpoint=model_dir/"checkpoints"/"last.ckpt",save_ckpt=True,save_last=True,save_optimizer=True,prune=False,keep_two=True)
    trainer.fit()
    return _write_completion(config,variant_dir,model_dir.parent)

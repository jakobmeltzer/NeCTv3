from __future__ import annotations

from pathlib import Path

import numpy as np

from ..common import read_json, write_json


def _checkpoint_epoch(path: Path) -> int:
    import torch
    try: state = torch.load(path, map_location="cpu", weights_only=False)
    except TypeError: state = torch.load(path, map_location="cpu")
    return int(state.get("epoch", -1))


def completed_model(output_dir: Path, steps: int, epochs: int) -> Path | None:
    marker = output_dir / "reconstruction" / f"k{steps}" / "completed.json"
    if not marker.exists(): return None
    data = read_json(marker); checkpoint = Path(data["checkpoint"])
    if not checkpoint.exists() or _checkpoint_epoch(checkpoint) < epochs: raise RuntimeError(f"Invalid K={steps} completion marker")
    return Path(data["model_directory"])


def _write_completion(output_dir: Path, steps: int, epochs: int, run_dir: Path) -> Path:
    model_dir = run_dir / "model"; checkpoint = model_dir / "checkpoints" / "last.ckpt"
    if not checkpoint.exists() or _checkpoint_epoch(checkpoint) < epochs: raise RuntimeError("Continuous checkpoint incomplete")
    root = output_dir / "reconstruction" / f"k{steps}"
    write_json(root / "completed.json", {
        "accumulation_steps": steps, "continuous_forward_model": "intensity", "epochs": epochs,
        "run_directory": str(run_dir), "model_directory": str(model_dir), "checkpoint": str(checkpoint),
        "checkpoint_epoch": _checkpoint_epoch(checkpoint), "fresh_matched_run": True,
    })
    return model_dir


def run_reconstruction(config: dict, output_dir: Path, steps: int) -> Path:
    import nect
    geom=config["geometry"]; vol=config["volume"]; rcfg=config["dynamic_reconstruction"]
    starts=np.load(output_dir/"projections"/"starts_nect_unwrapped_rad.npy")
    times=np.load(output_dir/"projections"/"timestamps_normalized.npy")
    geometry=nect.Geometry(mode="cone",DSO=geom["DSO_mm"],DSD=geom["DSD_mm"],nDetector=geom["nDetector_hw"],dDetector=geom["dDetector_hw_mm"],nVoxel=vol["shape_zyx"],dVoxel=vol["voxel_size_zyx_mm"],offOrigin=geom["offOrigin_zyx_mm"],offDetector=geom["offDetector_hw_mm"],COR=geom["COR_mm"],angles=starts,timesteps=times,radians=True)
    epochs=int(rcfg["epochs"]); root=(output_dir/"reconstruction"/f"k{steps}").resolve(); root.mkdir(parents=True,exist_ok=True)
    override={
        "epochs":epochs,"loss":rcfg["loss"],"batch_per_proj":rcfg["batch_per_proj"],"points_per_batch":rcfg["points_per_batch"],
        "points_per_ray":{"start":rcfg["points_per_ray"],"end":rcfg["points_per_ray"],"update_interval":1000,"linear":True},
        "downsampling_detector":{"start":1,"end":1,"update_interval":1000},"checkpoint_interval":float(rcfg["checkpoint_interval_seconds"]),
        "checkpoint_epoch":5,"image_interval":-1,"add_poisson":False,"use_extended_forward_model":False,"save_volume":False,
        "tv":0.0,"tv_temporal":0.0,"tv_spatial":0.0,"continous_scanning":True,"accumulation_steps":steps,
        "continuous_forward_model":"intensity",
    }
    write_json(root/"resolved_experiment.json",{"only_matched_difference":"accumulation_steps","accumulation_steps":steps,"memvstime":True,"continuous_forward_model":"intensity","expected_forward_cost_relative_to_k1":steps,"config_override":override})
    result=nect.reconstruct_continious_scan(geometry=geometry,projections=(output_dir/"projections"/"projections_physical.npy").resolve(),mode="dynamic",angles=starts,timesteps=times,radians=True,quality="high",niter=epochs,verbose=True,enc_arc="mixedcubes",exp_name=str(root),channel_order="NHW",config_override=override,save_ckpt=True,memvstime=True)
    if not isinstance(result,tuple) or len(result)!=2: raise RuntimeError(f"Unexpected continuous result: {result!r}")
    return _write_completion(output_dir,steps,epochs,Path(result[1]).resolve())


def resume_reconstruction(config: dict, output_dir: Path, steps: int, model_dir: Path) -> Path:
    from nect.reconstruct import reconstruct_from_config_file
    reconstruct_from_config_file(cfg=model_dir/"config.yaml",checkpoint=str(model_dir/"checkpoints"/"last.ckpt"),save_ckpt=True,save_last=True,save_optimizer=True,prune=False,keep_two=True)
    return _write_completion(output_dir,steps,int(config["dynamic_reconstruction"]["epochs"]),model_dir.parent)

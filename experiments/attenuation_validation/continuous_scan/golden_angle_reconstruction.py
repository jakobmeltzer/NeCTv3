from __future__ import annotations

from pathlib import Path
import numpy as np

from ..common import write_json
from .sensitivity_reconstruction import _checkpoint_epoch, _training_history


def completed_model(output_dir:Path,epochs:int=90)->Path|None:
    marker=output_dir/"reconstruction"/"completed.json"
    if not marker.exists():return None
    from ..common import read_json
    data=read_json(marker);ckpt=Path(data["checkpoint"])
    if not ckpt.exists() or _checkpoint_epoch(ckpt)<epochs:raise RuntimeError("Inconsistent reconstruction completion marker")
    return Path(data["model_directory"])


def _complete(output_dir:Path,run_dir:Path,config:dict)->Path:
    model=run_dir/"model";ckpt=model/"checkpoints"/"last.ckpt";epochs=int(config["dynamic_reconstruction"]["epochs"])
    if not ckpt.exists() or _checkpoint_epoch(ckpt)<epochs:raise RuntimeError("Incomplete checkpoint")
    write_json(output_dir/"training_history.json",_training_history(model));write_json(output_dir/"reconstruction"/"completed.json",{"model_directory":str(model),"checkpoint":str(ckpt),"checkpoint_epoch":_checkpoint_epoch(ckpt),"epochs":epochs,"accumulation_steps":4,"continuous_forward_model":"intensity","explicit_exposure_end_angles":True})
    return model


def run_fresh(config:dict,output_dir:Path)->Path:
    import nect
    geom=config["geometry"];vol=config["volume"];rcfg=config["dynamic_reconstruction"];p=output_dir/"projections"
    starts=np.load(p/"starts_nect_unwrapped_rad.npy");stops=np.load(p/"stops_nect_unwrapped_rad.npy");times=np.load(p/"timestamps_normalized.npy")
    geometry=nect.Geometry(mode="cone",DSO=geom["DSO_mm"],DSD=geom["DSD_mm"],nDetector=geom["nDetector_hw"],dDetector=geom["dDetector_hw_mm"],nVoxel=vol["shape_zyx"],dVoxel=vol["voxel_size_zyx_mm"],offOrigin=geom["offOrigin_zyx_mm"],offDetector=geom["offDetector_hw_mm"],COR=geom["COR_mm"],angles=starts,timesteps=times,radians=True)
    root=(output_dir/"reconstruction").resolve();root.mkdir(parents=True,exist_ok=True);epochs=90
    override={"epochs":epochs,"loss":rcfg["loss"],"batch_per_proj":rcfg["batch_per_proj"],"points_per_batch":rcfg["points_per_batch"],"points_per_ray":{"start":rcfg["points_per_ray"],"end":rcfg["points_per_ray"],"update_interval":1000,"linear":True},"downsampling_detector":{"start":1,"end":1,"update_interval":1000},"checkpoint_interval":float(rcfg["checkpoint_interval_seconds"]),"checkpoint_epoch":5,"image_interval":-1,"add_poisson":False,"use_extended_forward_model":False,"save_volume":False,"tv":0.0,"tv_temporal":0.0,"tv_spatial":0.0,"continous_scanning":True,"accumulation_steps":4,"continuous_forward_model":"intensity"}
    write_json(output_dir/"resolved_training_config.json",{"matched_variable":"acquisition sampling strategy only","fresh_initialization":True,"quality":"high","epochs":90,"K":4,"memvstime":True,"explicit_exposure_intervals":True,"config_override":override})
    result=nect.reconstruct_continious_scan(geometry=geometry,projections=(p/"projections_physical.npy").resolve(),mode="dynamic",angles=starts,exposure_end_angles=stops,timesteps=times,radians=True,quality="high",niter=epochs,verbose=True,enc_arc="mixedcubes",exp_name=str(root),channel_order="NHW",config_override=override,save_ckpt=True,memvstime=True)
    if not isinstance(result,tuple) or len(result)!=2:raise RuntimeError(f"Unexpected result: {result!r}")
    return _complete(output_dir,Path(result[1]).resolve(),config)


def resume(config:dict,output_dir:Path,model_dir:Path)->Path:
    from nect.config import get_cfg
    from nect.trainers.continous_scanning_trainer_mem import ContinousScanningTrainerMem
    cfg=get_cfg(model_dir/"config.yaml");trainer=ContinousScanningTrainerMem(config=cfg,checkpoint=model_dir/"checkpoints"/"last.ckpt",save_ckpt=True,save_last=True,save_optimizer=True,prune=False,keep_two=True);trainer.fit();return _complete(output_dir,model_dir.parent,config)

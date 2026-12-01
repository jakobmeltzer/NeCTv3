from __future__ import annotations

from pathlib import Path
import numpy as np

from ..common import write_json
from ..dynamic_phantom import state_index_for_time
from ..projections import project_with_tigre
from .acquisition import midpoint_subangles
from .golden_angle_acquisition import build_schedule, validate_schedule
from .projections import intensity_average_log


def generate_projections(config:dict,output_dir:Path)->dict:
    arrays=build_schedule(config);schedule=validate_schedule(config,arrays);gt=output_dir/"ground_truth"
    state_times=np.load(gt/"state_times_normalized.npy");fluids=np.load(gt/"fluid_masks.npy",mmap_mode="r");rock=np.load(gt/"rock_mask.npy").astype(bool)
    times=arrays["timestamps_normalized"].astype(np.float32);indices=np.asarray([state_index_for_time(state_times,float(t)) for t in times],dtype=np.int32)
    kref=int(config["acquisition"]["reference_quadrature_steps"]);sub=midpoint_subangles(arrays["starts_tigre_unwrapped_rad"],arrays["stops_tigre_unwrapped_rad"],kref)
    result=np.empty((len(times),*config["geometry"]["nDetector_hw"]),dtype=np.float32)
    for state in np.unique(indices):
        selected=np.flatnonzero(indices==state);volume=np.zeros(rock.shape,dtype=np.float32);volume[fluids[state]]=config["volume"]["fluid_attenuation_mm_inv"];volume[rock]=config["volume"]["rock_attenuation_mm_inv"]
        instant,_=project_with_tigre(volume,config,np.mod(sub[selected].ravel(),2*np.pi).astype(np.float32));instant=instant.reshape(len(selected),kref,*result.shape[1:]);result[selected]=intensity_average_log(instant,axis=1)
        print(f"[projections] state {int(state):02d}: {len(selected)} exposures",flush=True)
    if not np.isfinite(result).all():raise RuntimeError("Non-finite projections")
    root=output_dir/"projections";root.mkdir(parents=True,exist_ok=True);np.save(root/"projections_physical.npy",result);np.save(root/"ground_truth_state_indices.npy",indices)
    for name,value in arrays.items():np.save(root/f"{name}.npy",value)
    report={**schedule,"shape_nhw":list(result.shape),"quadrature_steps":kref,"intensity_averaging":"-log(mean(exp(-p_k)))","projection_units":"dimensionless physical line integral","timestamp_state_lookup":"right-continuous; midpoint state held fixed within each exposure","projection_min_max":[float(result.min()),float(result.max())]}
    write_json(root/"validation.json",report);write_json(root/"completed.json",{"validation":str(root/"validation.json")});return report

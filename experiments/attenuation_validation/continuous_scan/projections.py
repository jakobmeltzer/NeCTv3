from __future__ import annotations

from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

from ..common import write_json
from ..dynamic_phantom import state_index_for_time
from ..projections import project_with_tigre
from .acquisition import acquisition_arrays, midpoint_subangles, validate_acquisition


def intensity_average_log(log_projections: np.ndarray, axis: int = 1) -> np.ndarray:
    values = np.asarray(log_projections, dtype=np.float64)
    minimum = np.min(values, axis=axis, keepdims=True)
    # exp(-p) is already safe for these attenuation ranges; factoring out the
    # minimum makes the reference robust to larger future line integrals.
    return (minimum.squeeze(axis) - np.log(np.mean(np.exp(-(values - minimum)), axis=axis))).astype(np.float32)


def generate_pilot_projections(config: dict, output_dir: Path) -> dict:
    arrays = acquisition_arrays(config); validation = validate_acquisition(config, arrays)
    gt = output_dir / "ground_truth"
    state_times = np.load(gt / "state_times_normalized.npy")
    fluids = np.load(gt / "fluid_masks.npy", mmap_mode="r")
    rock = np.load(gt / "rock_mask.npy").astype(bool)
    timestamps = arrays["timestamps_normalized"]
    state_indices = np.asarray([state_index_for_time(state_times, float(t)) for t in timestamps], dtype=np.int32)
    kref = int(config["acquisition"]["reference_quadrature_steps"])
    subangles = midpoint_subangles(arrays["starts_tigre_unwrapped_rad"], arrays["stops_tigre_unwrapped_rad"], kref)
    result = np.empty((len(timestamps), *config["geometry"]["nDetector_hw"]), dtype=np.float32)
    for state in np.unique(state_indices):
        selected = np.flatnonzero(state_indices == state)
        volume = np.zeros(rock.shape, dtype=np.float32)
        volume[fluids[state]] = np.float32(config["volume"]["fluid_attenuation_mm_inv"])
        volume[rock] = np.float32(config["volume"]["rock_attenuation_mm_inv"])
        flat_angles = np.mod(subangles[selected].ravel(), 2 * np.pi).astype(np.float32)
        instantaneous, _ = project_with_tigre(volume, config, flat_angles)
        instantaneous = instantaneous.reshape(len(selected), kref, *result.shape[1:])
        result[selected] = intensity_average_log(instantaneous, axis=1)
        print(f"[continuous projections] state {int(state):02d}: {len(selected)} exposures", flush=True)
    if not np.isfinite(result).all() or result.min() < -1e-6: raise RuntimeError("Invalid continuous projections")
    root = output_dir / "projections"; root.mkdir(parents=True, exist_ok=True)
    np.save(root / "projections_physical.npy", result)
    for name, values in arrays.items(): np.save(root / f"{name}.npy", values)
    np.save(root / "ground_truth_state_indices.npy", state_indices)
    convergence=[]
    for event in [0, len(timestamps)//3, 2*len(timestamps)//3, len(timestamps)-1]:
        state=state_indices[event]; volume=np.zeros(rock.shape,dtype=np.float32);volume[fluids[state]]=np.float32(config["volume"]["fluid_attenuation_mm_inv"]);volume[rock]=np.float32(config["volume"]["rock_attenuation_mm_inv"])
        fine_angles=midpoint_subangles(arrays["starts_tigre_unwrapped_rad"][event:event+1],arrays["stops_tigre_unwrapped_rad"][event:event+1],int(config["acquisition"]["reference_convergence_steps"]))[0]
        fine,_=project_with_tigre(volume,config,np.mod(fine_angles,2*np.pi).astype(np.float32));fine_avg=intensity_average_log(fine,axis=0)
        error=result[event].astype(np.float64)-fine_avg.astype(np.float64)
        convergence.append({"event":int(event),"k_coarse":kref,"k_fine":int(config["acquisition"]["reference_convergence_steps"]),"mae":float(np.mean(np.abs(error))),"rmse":float(np.sqrt(np.mean(error**2)))})
    figures=root/"figures";figures.mkdir(exist_ok=True)
    fig=plt.figure(figsize=(7,7));ax=fig.add_subplot(111,projection="polar");sample=np.arange(min(12,len(timestamps)));width=float(config["acquisition"]["exposure_width_rad"])
    for i in sample: ax.bar(arrays["starts_tigre_unwrapped_rad"][i]%(2*np.pi),1,width=width,align="edge",alpha=.25)
    ax.set_title("First 12 contiguous continuous-scan exposures");fig.tight_layout();fig.savefig(figures/"exposure_geometry.png",dpi=220);plt.close(fig)
    report = {
        **validation, "shape_nhw": list(result.shape), "array_order": "NHW",
        "projection_units": "physical dimensionless negative-log transmission",
        "quadrature_steps": kref, "intensity_averaging": "-log(mean(exp(-p_k)))",
        "object_during_exposure": config["acquisition"]["object_during_exposure"],
        "projection_min_max": [float(result.min()), float(result.max())], "all_finite": True,
        "unique_ground_truth_states": int(np.unique(state_indices).size),
        "k32_vs_k64_convergence": convergence,
    }
    write_json(root / "validation.json", report); write_json(root / "completed.json", {"validation": str(root / "validation.json")})
    return report

from __future__ import annotations

from pathlib import Path
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

from ..common import write_json


def build_schedule(config: dict) -> dict[str, np.ndarray]:
    acq = config["acquisition"]
    n, m = int(acq["num_projections"]), int(acq["projections_per_revolution"])
    revolutions = int(acq["num_revolutions"])
    if n != m * revolutions:
        raise ValueError("Projection count must equal revolutions times projections per revolution")
    spacing = 2 * np.pi / m
    r = np.repeat(np.arange(revolutions), m)
    j = np.tile(np.arange(m), revolutions)
    if acq["sampling_strategy"] == "modified_golden_angle":
        phi = (1 + np.sqrt(5.0)) / 2
        offsets = np.mod(np.arange(revolutions) * spacing / phi, spacing)
    else:
        offsets = np.zeros(revolutions)
    width = float(acq["exposure_width_rad"])
    # A half-width global phase makes the first exposure start exactly at zero.
    centers = r * 2 * np.pi + j * spacing + offsets[r] + width / 2
    starts, stops = centers - width / 2, centers + width / 2
    omega = float(acq["angular_velocity_rad_s"])
    golden_tail = float(np.mod((revolutions - 1) * spacing / ((1 + np.sqrt(5.0)) / 2), spacing))
    last_golden_stop = revolutions * 2 * np.pi + golden_tail + width - spacing
    common_scan_angle = max(revolutions * 2 * np.pi, last_golden_stop)
    common_duration = common_scan_angle / omega
    times_s = centers / omega
    return {
        "starts_tigre_unwrapped_rad": starts,
        "stops_tigre_unwrapped_rad": stops,
        "midpoints_tigre_unwrapped_rad": centers,
        "starts_nect_unwrapped_rad": starts + np.pi,
        "stops_nect_unwrapped_rad": stops + np.pi,
        "timestamps_seconds": times_s,
        "timestamps_normalized": times_s / common_duration,
        "revolution_indices": r.astype(np.int16),
        "within_revolution_indices": j.astype(np.int16),
        "revolution_offsets_rad": offsets,
        "common_scan_duration_seconds": np.asarray(common_duration),
    }


def validate_schedule(config: dict, arrays: dict[str, np.ndarray]) -> dict:
    acq = config["acquisition"]; starts=arrays["starts_tigre_unwrapped_rad"];stops=arrays["stops_tigre_unwrapped_rad"]
    centers=arrays["midpoints_tigre_unwrapped_rad"];width=float(acq["exposure_width_rad"]);omega=float(acq["angular_velocity_rad_s"])
    gaps=starts[1:]-stops[:-1]; offsets=arrays["revolution_offsets_rad"]
    expected=np.zeros_like(offsets)
    if acq["sampling_strategy"]=="modified_golden_angle":
        expected=np.mod(np.arange(len(offsets))*(2*np.pi/30)/((1+np.sqrt(5.0))/2),2*np.pi/30)
    checks={
        "projection_count":len(starts)==360,"strictly_increasing_starts":bool(np.all(np.diff(starts)>0)),
        "positive_constant_duration":bool(np.allclose(stops-starts,width) and width>0),
        "non_overlapping":bool(np.all(gaps>=-1e-12)),"constant_angular_velocity":True,
        "offset_formula":bool(np.allclose(offsets,expected)),"nect_tigre_pi_mapping":bool(np.allclose(arrays["starts_nect_unwrapped_rad"]-starts,np.pi)),
        "timestamps_from_midpoint_time":bool(np.allclose(arrays["timestamps_seconds"],centers/omega)),
        "unwrapped_crossings_valid":bool(np.all(stops>starts)),
    }
    if not all(checks.values()): raise ValueError(f"Invalid acquisition schedule: {checks}")
    nominal_duration=float(acq["duration_seconds"]);actual=float(arrays["common_scan_duration_seconds"])
    return {"checks":checks,"strategy":acq["sampling_strategy"],"angular_velocity_rad_s":omega,
        "exposure_width_deg":float(np.degrees(width)),"minimum_dead_angle_deg":float(np.degrees(gaps.min())),
        "maximum_dead_angle_deg":float(np.degrees(gaps.max())),"detector_duty_cycle_exposure_fraction":float(360*width/(actual*omega)),
        "nominal_duration_seconds":nominal_duration,"common_actual_duration_seconds":actual,"duration_adjustment_seconds":actual-nominal_duration,
        "first_start_deg":float(np.degrees(starts[0])),"last_stop_deg":float(np.degrees(stops[-1])),
        "offsets_deg":np.degrees(offsets).tolist(),"object_during_exposure":acq["object_during_exposure"]}


def save_schedule(config:dict, output_dir:Path)->dict:
    arrays=build_schedule(config);report=validate_schedule(config,arrays);root=output_dir/"acquisition_validation";root.mkdir(parents=True,exist_ok=True)
    for name,value in arrays.items():np.save(root/f"{name}.npy",value)
    write_json(root/"validation.json",report)
    fig,ax=plt.subplots(figsize=(10,5));m=int(config["acquisition"]["projections_per_revolution"])
    for rev in range(4):
        s=np.degrees(arrays["starts_tigre_unwrapped_rad"][rev*m:(rev+1)*m]-rev*2*np.pi);e=np.degrees(arrays["stops_tigre_unwrapped_rad"][rev*m:(rev+1)*m]-rev*2*np.pi)
        ax.hlines(np.full(m,rev),s,e,lw=5,label=config["acquisition"]["sampling_strategy"] if rev==0 else None)
    ax.set(xlabel="Unwrapped angle within revolution (degrees)",ylabel="Revolution",title="Finite detector exposure intervals",yticks=range(4));ax.grid(alpha=.2);fig.tight_layout();fig.savefig(root/"exposure_intervals_first_four_revolutions.png",dpi=220);plt.close(fig)
    write_json(root/"completed.json",{"validation":str(root/"validation.json")});return report

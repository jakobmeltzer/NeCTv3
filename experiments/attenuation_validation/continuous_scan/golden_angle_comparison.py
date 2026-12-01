from __future__ import annotations

import csv
from pathlib import Path
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

from ..common import read_json,write_json


def generate_comparison(root:Path,historical:Path)->dict:
    specs={"uniform_control":root/"uniform_control","modified_golden_angle":root/"modified_golden_angle","previous_uniform_12deg":historical}
    missing=[]
    for name,path in specs.items():
        for required in [path/"evaluation"/"metrics.json",path/"evaluation"/"volumes"/"evaluation_series.npz"]:
            if not required.exists():missing.append(f"{name}: {required}")
    out=root/"comparison";out.mkdir(parents=True,exist_ok=True)
    if missing:write_json(out/"pending.json",{"complete":False,"missing":missing});return {"complete":False,"missing":missing}
    data={};rows=[]
    for name,path in specs.items():
        metrics=read_json(path/"evaluation"/"metrics.json");series=np.load(path/"evaluation"/"volumes"/"evaluation_series.npz");data[name]=(metrics,series)
        for frame in metrics["frames"]:rows.append({"run":name,"matched_principal_comparison":name!="previous_uniform_12deg","time_normalized":frame["time_normalized"],"whole_volume_mae_mm_inv":frame["whole_volume"]["mae_mm_inv"],"whole_volume_rmse_mm_inv":frame["whole_volume"]["rmse_mm_inv"],"rock_mae_mm_inv":frame["rock"]["mae_mm_inv"],"fluid_mae_mm_inv":frame["fluid"].get("mae_mm_inv"),"air_mae_mm_inv":frame["air"].get("mae_mm_inv"),"fluid_iou_known_pore":frame["fluid_segmentation_known_pore"]["iou"],"fluid_iou_whole_volume":frame["fluid_segmentation_practical_whole_volume"]["iou"],"fluid_precision":frame["fluid_segmentation_known_pore"]["precision"],"fluid_recall":frame["fluid_segmentation_known_pore"]["recall"],"true_saturation":frame["true_fluid_saturation"],"estimated_saturation":frame["estimated_fluid_saturation_known_pore"],"saturation_error":frame["saturation_error"],"internal_interface_mae_mm_inv":frame["regions"]["all_material_interfaces"]["mae_mm_inv"],"outer_4_voxel_mae_mm_inv":frame["outer_volume_boundary"]["within_4_voxels"]["mae_mm_inv"]})
    with (out/"metrics_by_time.csv").open("w",newline="",encoding="utf-8") as h:w=csv.DictWriter(h,fieldnames=list(rows[0]));w.writeheader();w.writerows(rows)
    figures=out/"figures";figures.mkdir(exist_ok=True);times=np.asarray(data["uniform_control"][1]["times"]);labels={"uniform_control":"Matched uniform 6°","modified_golden_angle":"Modified golden angle 6°","previous_uniform_12deg":"Previous uniform 12° (unmatched)"}
    fig,axes=plt.subplots(2,1,figsize=(11,6),sharex=True)
    for ax,run in zip(axes,["uniform_control","modified_golden_angle"]):
        starts=np.load(specs[run]/"acquisition_validation"/"starts_tigre_unwrapped_rad.npy");stops=np.load(specs[run]/"acquisition_validation"/"stops_tigre_unwrapped_rad.npy")
        for rev in range(4):
            sl=slice(rev*30,(rev+1)*30);s=np.degrees(starts[sl]-rev*2*np.pi);e=np.degrees(stops[sl]-rev*2*np.pi);ax.hlines(np.full(30,rev),s,e,lw=4)
        ax.set(ylabel="Revolution",title=labels[run],yticks=range(4));ax.grid(alpha=.2)
    axes[-1].set_xlabel("Unwrapped angle within revolution (degrees)");fig.tight_layout();fig.savefig(figures/"angular_sampling_intervals.png",dpi=220);plt.close(fig)
    def plot(key,ylabel,name,truth=False):
        fig,ax=plt.subplots(figsize=(8,4.7))
        if truth:ax.plot(times,[r["true_saturation"] for r in rows if r["run"]=="uniform_control"],"k-o",label="Ground truth")
        for run in specs:ax.plot(times,[r[key] for r in rows if r["run"]==run],"o-",label=labels[run])
        ax.set(xlabel="Normalized time",ylabel=ylabel);ax.grid(alpha=.25);ax.legend();fig.tight_layout();fig.savefig(figures/name,dpi=220);plt.close(fig)
    plot("estimated_saturation","Pore-space fluid saturation","fluid_saturation.png",True);plot("whole_volume_mae_mm_inv","Whole-volume MAE (mm$^{-1}$)","attenuation_mae.png");plot("fluid_iou_known_pore","Fluid IoU within known pores","fluid_iou.png")
    fig,ax=plt.subplots(figsize=(9,5))
    for run in ["uniform_control","modified_golden_angle"]:
        history=read_json(specs[run]/"training_history.json")["epochs"];ax.plot([x["epoch"] for x in history],[x["average_projection_loss"] for x in history],label=labels[run])
    ax.set(xlabel="Epoch",ylabel="Projection loss",yscale="log");ax.grid(alpha=.25);ax.legend();fig.tight_layout();fig.savefig(figures/"training_loss.png",dpi=220);plt.close(fig)
    gt=np.asarray(data["uniform_control"][1]["ground_truth"]);ti=3;z=gt.shape[1]//2;errs=np.concatenate([(np.asarray(data[r][1]["reconstruction"])[ti]-gt[ti]).ravel() for r in specs]);lim=max(.002,float(np.percentile(np.abs(errs),99)))
    fig,axes=plt.subplots(2,4,figsize=(15,7));axes[0,0].imshow(gt[ti,z],origin="lower",cmap="gray",vmin=0,vmax=.02);axes[0,0].set_title("Ground truth");axes[1,0].axis("off")
    for col,run in enumerate(specs,1):rec=np.asarray(data[run][1]["reconstruction"])[ti];axes[0,col].imshow(rec[z],origin="lower",cmap="gray",vmin=0,vmax=.02);axes[0,col].set_title(labels[run]);axes[1,col].imshow((rec-gt[ti])[z],origin="lower",cmap="coolwarm",vmin=-lim,vmax=lim);axes[1,col].set_title("Signed error")
    fig.suptitle("Central slice at t=0.5");fig.tight_layout();fig.savefig(figures/"slices_t0.5.png",dpi=220);plt.close(fig)
    summaries={}
    for run in specs:
        history_path=specs[run]/"training_history.json";history=read_json(history_path)["epochs"] if history_path.exists() else []
        summaries[run]={"mean_whole_volume_mae_mm_inv":float(np.mean([r["whole_volume_mae_mm_inv"] for r in rows if r["run"]==run])),"mean_fluid_iou_known_pore":float(np.mean([r["fluid_iou_known_pore"] for r in rows if r["run"]==run])),"t0.5_saturation_error":next(r["saturation_error"] for r in rows if r["run"]==run and np.isclose(r["time_normalized"],.5)),"rock_temporal_stability":data[run][0]["stationary_rock_temporal_std_mean_mm_inv"],"training_time_seconds":history[-1]["elapsed_seconds"] if history else None,"final_projection_loss":history[-1]["average_projection_loss"] if history else None}
    delta={key:summaries["modified_golden_angle"][key]-summaries["uniform_control"][key] for key in summaries["uniform_control"]}
    report={"complete":True,"principal_comparison":"modified_golden_angle minus matched uniform_control","historical_reference_is_unmatched":True,"summaries":summaries,"principal_delta":delta,"interpretation_note":"Attribute differences only to sampling after confirming schedule/config manifests; the historical 12-degree run changes exposure width."};write_json(out/"comparison.json",report);write_json(out/"completed.json",{"comparison":str(out/"comparison.json")});(out/"pending.json").unlink(missing_ok=True);return report

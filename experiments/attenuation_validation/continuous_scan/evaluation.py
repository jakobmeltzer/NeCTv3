from __future__ import annotations

import os
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

from ..common import read_json, write_json
from ..dynamic_evaluation import evaluate_dynamic


def evaluate_run(output_dir: Path, model_dir: Path, config: dict, steps: int) -> dict:
    run_root=output_dir/"runs"/f"k{steps}"; run_root.mkdir(parents=True,exist_ok=True)
    for name in ["ground_truth","projections"]:
        link=run_root/name
        if not link.exists(): os.symlink(os.path.relpath(output_dir/name,run_root),link,target_is_directory=True)
    return evaluate_dynamic(run_root,model_dir,config)


def compare_runs(output_dir: Path) -> dict:
    runs={k:read_json(output_dir/"runs"/f"k{k}"/"evaluation"/"metrics.json") for k in [1,4]}
    series={k:np.load(output_dir/"runs"/f"k{k}"/"evaluation"/"volumes"/"evaluation_series.npz") for k in [1,4]}
    times=np.asarray(series[1]["times"]); rows=[]
    for k in [1,4]:
        for frame in runs[k]["frames"]:
            rows.append({"k":k,"time_normalized":frame["time_normalized"],"whole_volume_mae_mm_inv":frame["whole_volume"]["mae_mm_inv"],"whole_volume_rmse_mm_inv":frame["whole_volume"]["rmse_mm_inv"],"rock_mae_mm_inv":frame["rock"]["mae_mm_inv"],"fluid_mae_mm_inv":frame["fluid"].get("mae_mm_inv"),"air_mae_mm_inv":frame["air"].get("mae_mm_inv"),"fluid_iou_known_pore":frame["fluid_segmentation_known_pore"]["iou"],"fluid_iou_whole_volume":frame["fluid_segmentation_practical_whole_volume"]["iou"],"estimated_saturation":frame["estimated_fluid_saturation_known_pore"],"saturation_error":frame["saturation_error"],"internal_interface_mae_mm_inv":frame["regions"]["all_material_interfaces"]["mae_mm_inv"],"outer_4_voxel_mae_mm_inv":frame["outer_volume_boundary"]["within_4_voxels"]["mae_mm_inv"]})
    root=output_dir/"comparison"; figures=root/"figures"; figures.mkdir(parents=True,exist_ok=True)
    import csv
    with (root/"metrics_by_time.csv").open("w",newline="",encoding="utf-8") as h: w=csv.DictWriter(h,fieldnames=list(rows[0]));w.writeheader();w.writerows(rows)
    training_times={}; loss_histories={}
    for k in [1,4]:
        marker=read_json(output_dir/"reconstruction"/f"k{k}"/"completed.json"); loss_file=Path(marker["model_directory"])/"epoch_losses.txt"; elapsed=None
        losses=[];seconds=[]
        if loss_file.exists():
            import re
            for line in loss_file.read_text(encoding="utf-8").splitlines():
                match=re.search(r"epoch=(\d+), avg_loss=([^,]+), time=([0-9.]+)s",line)
                if match: losses.append(float(match.group(2)));seconds.append(float(match.group(3)))
            elapsed=seconds[-1] if seconds else None
        training_times[f"k{k}"]=elapsed
        loss_histories[f"k{k}"]={"average_projection_domain_loss_by_epoch":losses,"elapsed_seconds_by_epoch":seconds}
    report={"matched_difference":"K only; K=1 and K=4 use identical measured projections, geometry, timestamps, model, seed, epochs and loss","rows":rows,"rock_temporal_stability":{f"k{k}":runs[k]["stationary_rock_temporal_std_mean_mm_inv"] for k in [1,4]},"training_time_seconds":training_times,"training_histories":loss_histories}
    def plot(key,ylabel,name,truth=False):
        fig,ax=plt.subplots(figsize=(7,4.5))
        if truth: ax.plot(times,[f["true_fluid_saturation"] for f in runs[1]["frames"]],"k-o",label="Ground truth")
        for k in [1,4]:
            subset=[r for r in rows if r["k"]==k]; ax.plot(times,[r[key] for r in subset],"o-",label=f"K={k}")
        ax.set(xlabel="Normalized time",ylabel=ylabel);ax.grid(alpha=.25);ax.legend();fig.tight_layout();fig.savefig(figures/name,dpi=220);plt.close(fig)
    plot("whole_volume_mae_mm_inv","Whole-volume MAE (mm$^{-1}$)","mae_vs_time.png")
    plot("fluid_iou_known_pore","Fluid IoU","iou_vs_time.png")
    plot("estimated_saturation","Fluid saturation","saturation_vs_time.png",True)
    fig,ax=plt.subplots(figsize=(7,4.5))
    for k in [1,4]: ax.plot(np.arange(len(loss_histories[f"k{k}"]["average_projection_domain_loss_by_epoch"])),loss_histories[f"k{k}"]["average_projection_domain_loss_by_epoch"],label=f"K={k}")
    ax.set(xlabel="Epoch",ylabel="Mean projection-domain training loss",yscale="log");ax.grid(alpha=.25);ax.legend();fig.tight_layout();fig.savefig(figures/"training_loss.png",dpi=220);plt.close(fig)
    gt=np.asarray(series[1]["ground_truth"]); z=gt.shape[1]//2; errlim=max(.002,float(max(np.percentile(np.abs(np.asarray(series[k]["reconstruction"])-gt),99) for k in [1,4])))
    for i,t in enumerate(times):
        fig,axes=plt.subplots(2,3,figsize=(12,7));axes[0,0].imshow(gt[i,z],origin="lower",cmap="gray",vmin=0,vmax=.02);axes[0,0].set_title(f"GT t={t:.2f}");axes[1,0].axis("off")
        for col,k in enumerate([1,4],1):
            rec=np.asarray(series[k]["reconstruction"])[i];axes[0,col].imshow(rec[z],origin="lower",cmap="gray",vmin=0,vmax=.02);axes[0,col].set_title(f"K={k}");axes[1,col].imshow((rec-gt[i])[z],origin="lower",cmap="coolwarm",vmin=-errlim,vmax=errlim);axes[1,col].set_title("Signed error")
        fig.tight_layout();fig.savefig(figures/f"matched_slices_t{i:02d}.png",dpi=190);plt.close(fig)
    write_json(root/"comparison.json",report);write_json(root/"completed.json",{"comparison":str(root/"comparison.json")});return report

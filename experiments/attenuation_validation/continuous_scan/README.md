# Continuous-scanning validation and pilot

This focused experiment first validates NeCT's inherited fly-scan forward model, then reconstructs one shared dynamic dataset with K=1 and K=4. Existing Stage 3 outputs are read-only.

## Audit result

The inherited trainers averaged normalized log projections. Physical detectors average transmitted intensities. The selectable `continuous_forward_model: intensity` mode implements the corrected log-of-mean-transmission expression, while `legacy_log` preserves the inherited behavior. See `AUDIT.md`.

## Pilot configuration

- exact copied Stage 3 PoreSpy rock and 41 invasion states;
- 360 contiguous exposures over 12 constant-speed revolutions;
- 12 degrees per exposure, with midpoint timestamps `(i+0.5)/360`;
- 128x128 detector, 1.5 mm pitch, DSO 1000 mm, DSD 1500 mm;
- physical TIGRE measurements using Kref=32 intensity averaging, checked against Kref=64 at selected events;
- object held at its exposure-midpoint state during each exposure;
- fresh MixedCubes models, 30 epochs, identical settings except K=1 versus K=4;
- corrected intensity-domain continuous forward model and time-efficient trainer on the A100.

## IDUN

Forward validation only:

```bash
cd /cluster/work/jakobkm/NeCTv3
source .venv/bin/activate
python -u experiments/attenuation_validation/continuous_scan/run_experiment.py --stage audit
python -u experiments/attenuation_validation/continuous_scan/run_experiment.py --stage forward
```

Complete resumable workflow:

```bash
cd /cluster/work/jakobkm/NeCTv3
mkdir -p experiments/attenuation_validation/logs
sbatch experiments/attenuation_validation/continuous_scan/run_idun.slurm
```

Resubmit the same batch script after a time limit. Completed stages and models are reused; an in-run checkpoint is resumed. The K=4 forward pass uses approximately four times the network/ray evaluations of K=1. The time-efficient implementation also holds K activation graphs, which is expected to fit on an A100 with the shared one-million-point batch configuration. If it does not, change both runs to the memory-efficient mode rather than changing only K=4's spatial sampling or model.

Outputs are isolated under `experiments/attenuation_validation/outputs/continuous_scan_pilot/`. If the Stage A numerical gate fails, the runner stops before generating or reconstructing the dynamic pilot.

Individual recovery stages are `prepare`, `projections`, `reconstruct-k1`, `reconstruct-k4`, `evaluate`, and `compare`.

## Sensitivity and convergence follow-up

The follow-up reuses the completed pilot projection stack without regenerating the phantom or acquisition:

- `k8_30epochs`: K=8, 30 epochs; only K changes relative to K=4/30.
- `k4_90epochs`: K=4, fresh 90-epoch initialization; the optimizer budget and cosine-schedule duration change relative to K=4/30.

Submit either job independently:

```bash
sbatch experiments/attenuation_validation/continuous_scan/run_k8_30epochs_idun.slurm
sbatch experiments/attenuation_validation/continuous_scan/run_k4_90epochs_idun.slurm
```

Outputs are written to:

```text
experiments/attenuation_validation/outputs/continuous_scan_pilot/k8_30epochs/
experiments/attenuation_validation/outputs/continuous_scan_pilot/k4_90epochs/
experiments/attenuation_validation/outputs/continuous_scan_pilot/sensitivity_comparison/
```

Each job trains, evaluates, and attempts to regenerate the four-run comparison. If the other new run is unfinished, comparison generation writes `pending.json` and exits successfully. Rerun only comparison generation with:

```bash
python -u experiments/attenuation_validation/continuous_scan/run_sensitivity_experiment.py \
  --experiment k4_90epochs --stage compare
```

## Modified golden-angle continuous scan

This matched acquisition experiment compares uniform and modified golden-angle
triggering with 360 projections, 12 revolutions, 6-degree non-overlapping
exposures, K=4 and fresh 90-epoch MixedCubes training. Both schedules use one
constant-speed unwrapped trajectory and explicit per-projection exposure ends.
The previous 12-degree K=4/90 result is plotted only as an unmatched historical
reference.

Validate either schedule without TIGRE or training:

```bash
python -u experiments/attenuation_validation/continuous_scan/run_golden_angle_experiment.py --variant uniform_control --stage validate
python -u experiments/attenuation_validation/continuous_scan/run_golden_angle_experiment.py --variant modified_golden_angle --stage validate
```

On IDUN, submit the independent matched jobs:

```bash
sbatch experiments/attenuation_validation/continuous_scan/run_golden_uniform_idun.slurm
sbatch experiments/attenuation_validation/continuous_scan/run_golden_modified_idun.slurm
```

Each runner resumes by completion marker and regenerates the comparison after
both evaluations exist. Individual stages are `validate`, `project`, `train`,
`evaluate`, and `compare`. Results are isolated under
`experiments/attenuation_validation/outputs/continuous_scan_golden_angle/`.

The new runs persist epoch-end projection loss, elapsed time, realized learning rate, and peak allocated/reserved VRAM. The original K=1/K=4 runs predate VRAM-file persistence. Their peak memory is recovered only when a saved `vram.txt` or an unambiguous original Slurm log containing exactly the two sequential baseline peaks is available; otherwise it is reported as unavailable and never estimated.

The optional epoch-30/60 evaluations for the 90-epoch model are not introduced here: the existing time-based rolling checkpoint system does not guarantee those exact epoch checkpoints, and adding a separate checkpoint/evaluation framework would expand the experiment beyond its required final 90-epoch result.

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

# Improved Stage 3 acquisition

This experiment preserves the original Stage 3 ground truth and changes only the CT acquisition and fresh reconstruction:

- 720 projections and the exact original `linspace(0, 1, 720)` timestamps;
- 24 chronological revolutions with 30 uniform views per revolution;
- NeCT's hybrid golden-section start offset between revolutions;
- a 128×128 detector at the unchanged 1.5 mm pitch;
- a fresh 90-epoch MixedCubes reconstruction.

The independent output is `outputs/stage3_acquisition_improved`. Original Stage 3 outputs are read-only baselines. The copied ground-truth arrays are SHA-256 checked against `outputs/stage3_dynamic`.

## CPU-only diagnostic

Run this locally or on an IDUN login node before allocating a GPU:

```bash
python -u experiments/attenuation_validation/run_improved_acquisition_experiment.py --diagnostic-only
```

This copies/verifies the existing ground truth, checks the angle formula, uniqueness, acquisition order, timestamps, TIGRE-to-NeCT pi mapping, and analytically projects every volume corner to test detector coverage. It does not create projections or reconstruct.

## IDUN execution

```bash
cd /cluster/work/jakobkm/NeCTv3
mkdir -p experiments/attenuation_validation/logs
sbatch experiments/attenuation_validation/run_improved_acquisition_idun.slurm
```

The batch script runs all stages. If the 24-hour job ends during training, submit the same script again; the runner resumes the checkpoint inside this run. It never resumes either baseline model and never writes into their directories.

Individual recovery stages are also available:

```bash
python -u experiments/attenuation_validation/run_improved_acquisition_experiment.py --stage projections
python -u experiments/attenuation_validation/run_improved_acquisition_experiment.py --stage reconstruct
python -u experiments/attenuation_validation/run_improved_acquisition_experiment.py --stage evaluate
python -u experiments/attenuation_validation/run_improved_acquisition_experiment.py --stage compare
```

The comparison requires completed evaluations in `stage3_dynamic`, `stage3_dynamic_90epochs`, and the improved output. Results are written under `comparison/`, with per-time CSV data, aggregate JSON, and matched figures. Because detector size and angular schedule change together, the comparison cannot separately attribute improvements to either factor. The final stored state still has only one projection; intermediate times are therefore the primary test of acquisition quality.

The 128×128 TIGRE projection generation handles about 3.9 times as many detector rays as 65×65. MixedCubes retains its fixed sampled-ray batch settings, so its optimizer-step workload is not expected to scale by the full detector-pixel ratio, although data handling and projection generation do increase.

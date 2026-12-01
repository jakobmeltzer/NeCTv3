#!/bin/bash
#SBATCH --job-name=nect-cont-golden6
#SBATCH --partition=GPUQ
#SBATCH --time=24:00:00
#SBATCH --gres=gpu:a100:1
#SBATCH --cpus-per-task=8
#SBATCH --mem=64G
#SBATCH --exclude=idun-07-06
#SBATCH --output=experiments/attenuation_validation/logs/continuous-golden6-%j.out
#SBATCH --error=experiments/attenuation_validation/logs/continuous-golden6-%j.err
set -euo pipefail
cd /cluster/work/jakobkm/NeCTv3
module purge
module load GCCcore/14.2.0
module load CUDA/12.8.0
export LD_LIBRARY_PATH="/cluster/apps/eb/software/GCCcore/14.2.0/lib64:${LD_LIBRARY_PATH:-}"
source /cluster/work/jakobkm/NeCTv3/.venv/bin/activate
mkdir -p experiments/attenuation_validation/logs
echo "Node: $(hostname) Job: ${SLURM_JOB_ID} Started: $(date --iso-8601=seconds)"
ldd nect/sampling/ct_sampling*.so | grep libstdc++
python - <<'PY'
import nect.sampling.ct_sampling, tigre, torch
assert torch.cuda.is_available(), "CUDA unavailable"
print(torch.cuda.get_device_name(0), torch.version.cuda)
PY
python -u experiments/attenuation_validation/continuous_scan/run_golden_angle_experiment.py --variant modified_golden_angle
echo "Finished: $(date --iso-8601=seconds)"

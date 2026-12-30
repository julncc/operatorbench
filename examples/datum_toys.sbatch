#!/bin/bash
#SBATCH --job-name=datum_toys
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=52
#SBATCH --gres=gpu:8
#SBATCH --array=0,2-4,7-12%5
#SBATCH --output=logs/%x_%A_%a.out
#SBATCH --error=logs/%x_%A_%a.err
set -euo pipefail

project_dir="${SLURM_SUBMIT_DIR:?Submit from the parent of datum/ and operatorbench/}"
case_id="${SLURM_ARRAY_TASK_ID:?Submit as a Slurm array job}"
config=operatorbench/examples/all_experiments.json
image="${IMAGE:-$project_dir/../../../../singularity/framework_neuralop.sif}"
if [[ ! -r "$project_dir/$config" || ! -d "$project_dir/datum/src/datum" ]]; then
    echo "Submit from the directory containing both checkouts. Got $project_dir" >&2
    exit 1
fi
if [[ ! -r "$image" ]]; then
    echo "Cannot read $image. Set IMAGE to the Singularity image path." >&2
    exit 1
fi

export SINGULARITYENV_PYTHONPATH=/work/operatorbench/src:/work/datum/src
export SINGULARITYENV_MPLBACKEND=Agg
export SINGULARITYENV_OMP_NUM_THREADS=1 SINGULARITYENV_OPENBLAS_NUM_THREADS=1 SINGULARITYENV_MKL_NUM_THREADS=1

exec singularity exec --nv --bind "$project_dir:/work" --pwd /work "$image" \
    python -u -m operatorbench.datum_toys "/work/$config" "$case_id" "$@"

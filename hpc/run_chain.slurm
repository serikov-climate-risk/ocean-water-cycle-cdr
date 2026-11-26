#!/bin/bash
# SLURM job for the processing chain. Written for a generic cluster and not
# tested on one: adapt partition, module names and paths before use.
#SBATCH --job-name=owcc
#SBATCH --cpus-per-task=4
#SBATCH --mem=8G
#SBATCH --time=02:00:00
#SBATCH --output=logs/slurm-%j.log

set -euo pipefail
cd "${SLURM_SUBMIT_DIR:?submit from the project folder}"
source "${OWCC_VENV:?path of the Python environment}/bin/activate"
export PYTHONPATH=src
export OMP_NUM_THREADS="${SLURM_CPUS_PER_TASK:-1}"

# inputs are downloaded beforehand on a node with network access
python -m owcc.run

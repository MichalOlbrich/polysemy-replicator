#!/bin/bash
#SBATCH --job-name=oed_perturbation
#SBATCH --partition=cpu-troja
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=1
#SBATCH --mem=32G
#SBATCH --output=oed_replicator-%j.out
#SBATCH --error=oed_replicator-%j.err

set -eu
cd "$SLURM_SUBMIT_DIR"

export OPENBLAS_NUM_THREADS=1
export MKL_NUM_THREADS=1
export OMP_NUM_THREADS=1

exec .venv/bin/python -u -m src.perturbation_analysis.random_sample

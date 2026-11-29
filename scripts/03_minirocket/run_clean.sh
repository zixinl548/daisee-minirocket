#!/bin/bash
#SBATCH --job-name=cvclean
#SBATCH --cpus-per-task=8
#SBATCH --mem=64G
#SBATCH --time=20:00:00
#SBATCH --output=au_out/logs/cv_clean.out

PY=$HOME/.conda/envs/ts_env/bin/python
export OMP_NUM_THREADS=8
cd "${PROJECT_ROOT:-.}"
$PY cv_clean.py

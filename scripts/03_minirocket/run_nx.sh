#!/bin/bash
#SBATCH --job-name=nx
#SBATCH --cpus-per-task=8
#SBATCH --mem=48G
#SBATCH --time=04:00:00
#SBATCH --output=au_out/logs/next.out

PY=$HOME/.conda/envs/ts_env/bin/python
cd "${PROJECT_ROOT:-.}"
$PY next.py

#!/bin/bash
#SBATCH --job-name=bd1
#SBATCH --partition=gpu_batch
#SBATCH --time=01:30:00
#SBATCH --cpus-per-task=4
#SBATCH --mem=48G
#SBATCH --gres=gpu:1
#SBATCH --output=/home/ivan.specht/antiGen-data-revised/work/freq/branching/logs/%x_%j.out
# antiGen NOTES s224: stage 1 held-out check at one cutoff. args: month year
cd /home/ivan.specht/antiGen-data-revised/work/freq/branching
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1
python -u bd_stage1.py "$@" > logs/s1_${1}_${2}_lam${LAMS}.log 2>&1

#!/bin/bash
#SBATCH --job-name=bdreal
#SBATCH --partition=gpu_batch
#SBATCH --time=20:00:00
#SBATCH --cpus-per-task=4
#SBATCH --mem=64G
#SBATCH --gres=gpu:1
#SBATCH --output=/home/ivan.specht/antiGen-data-revised/work/freq/branching/logs/%x_%j.out
# antiGen NOTES s226: regional model on real data (bd_reg_real_run.py); settings by environment
# (export, then --export=ALL). arg: log name
cd /home/ivan.specht/antiGen-data-revised/work/freq/branching
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1
python -u bd_reg_real_run.py > logs/$1.log 2>&1

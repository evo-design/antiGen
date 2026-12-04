#!/bin/bash
#SBATCH --job-name=bdreg
#SBATCH --partition=gpu_batch
#SBATCH --time=12:00:00
#SBATCH --cpus-per-task=4
#SBATCH --mem=48G
#SBATCH --gres=gpu:1
#SBATCH --output=/home/ivan.specht/antiGen-data-revised/work/freq/branching/logs/%x_%j.out
# antiGen NOTES s226: one regional MCMC run (bd_reg_run.py); settings by environment (export, then --export=ALL). arg: log name
cd /home/ivan.specht/antiGen-data-revised/work/freq/branching
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1
python -u bd_reg_run.py > logs/$1.log 2>&1

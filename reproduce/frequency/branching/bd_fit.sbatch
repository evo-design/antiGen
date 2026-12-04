#!/bin/bash
#SBATCH --job-name=bdfit
#SBATCH --partition=gpu_batch
#SBATCH --time=02:00:00
#SBATCH --cpus-per-task=4
#SBATCH --mem=48G
#SBATCH --gres=gpu:1
#SBATCH --output=/home/ivan.specht/antiGen-data-revised/work/freq/branching/logs/%x_%j.out
# antiGen NOTES s224: one configuration of the birth-death model at one cutoff. args: month year
cd /home/ivan.specht/antiGen-data-revised/work/freq/branching
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1
python -u bd_fit.py "$@" > logs/${TAG}_${1}_${2}.log 2>&1

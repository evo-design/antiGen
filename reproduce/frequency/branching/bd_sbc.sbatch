#!/bin/bash
#SBATCH --job-name=bdsbc
#SBATCH --partition=gpu_batch
#SBATCH --time=06:00:00
#SBATCH --cpus-per-task=6
#SBATCH --mem=48G
#SBATCH --gres=gpu:1
#SBATCH --output=/home/ivan.specht/antiGen-data-revised/work/freq/branching/logs/%x_%j.out
# antiGen NOTES s226: calibration chains (sbc_worker.sh), 2 workers on one GPU (20 GB). args: replicate ids, split between the workers
cd /home/ivan.specht/antiGen-data-revised/work/freq/branching
a=("$@")
h=$(( (${#a[@]} + 1) / 2 ))
./sbc_worker.sh 0 "${a[@]:0:$h}" &
./sbc_worker.sh 0 "${a[@]:$h}" &
wait

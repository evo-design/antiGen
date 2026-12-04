#!/bin/bash
#SBATCH --job-name=bdsbcsum
#SBATCH --partition=cpu_batch
#SBATCH --time=00:30:00
#SBATCH --cpus-per-task=2
#SBATCH --mem=16G
#SBATCH --output=/home/ivan.specht/antiGen-data-revised/work/freq/branching/logs/%x_%j.out
# antiGen NOTES s226: calibration summary once the chains end (sbc_summary.py) -> logs/sbc/summary.txt
cd /home/ivan.specht/antiGen-data-revised/work/freq/branching
{ date; python sbc_summary.py sbc truth; echo; python sbc_summary.py sbc crude; echo; echo "failed logs:"; grep -l Traceback logs/sbc/*.log; } > logs/sbc/summary.txt 2>&1

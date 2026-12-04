#!/bin/bash
# antiGen NOTES s226: calibration chains for replicates $2.. on GPU $1, every truth start first (stationary from
# sweep 0 if the sampler is right), then the data-only starts, skipping finished ones.
cd /home/ivan.specht/antiGen-data-revised/work/freq/branching
export CUDA_VISIBLE_DEVICES=$1 OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 UNSEEN=${UNSEEN:-taylor} LOG=25
tag=${TAG:-sbc}
shift
for init in truth crude; do
  for i in "$@"; do
    f=logs/$tag/rep_${i}_$init.log
    grep -q "^RES" $f 2>/dev/null && continue
    if [ $init = truth ]; then sw=240; bu=40; pin=0; else sw=${CRUDE_SWEEPS:-400}; bu=$((sw/2)); pin=20; fi
    DATA=diag/sbc/rep_$i.pkl INIT=$init SWEEPS=$sw BURN=$bu PIN=$pin SAVE=draws/$tag/rep_${i}_$init.npz python -u bd_reg_run.py > $f 2>&1
  done
done

# Birth–death models for genotype counts

Scripts for the stochastic birth–death–mutation–migration–sampling model of H3N2 HA genotype
counts (`docs/NOTES.md` s224–s226). They use `antiGen.frequency`.

| files | what |
|---|---|
| `bd_reg.py` | regional model with fitness (`RegModel`), its MCMC sampler (`RegSampler`) and the simulators |
| `bd_mcmc.py` | step laws and the single-region sampler that `bd_reg.py` builds on |
| `bd_reg_run.py`, `bd_reg.sbatch` | one chain on simulated data, scored against the truth |
| `bd_reg_sbc_gen.py`, `sbc_worker.sh`, `bd_sbc.sbatch`, `sbc_summary.py`, `bd_sbc_summary.sbatch` | simulation-based calibration: data drawn from the inference priors, chains from the truth and from the data alone, summary |
| `bd_reg_real.py`, `bd_reg_real_run.py`, `bd_reg_real.sbatch` | real data: build one cutoff's inputs, run a chain |
| `bd_reg_check.py`, `score_check.py`, `drift_diag.py` | checks of the likelihood and the sampler |
| `bd_fit.py`, `bd_stage1.py`, `bd_*check.py`, `bd_summary.py`, `s1_summary.py`, `prof.py` | the earlier filter-based model (s224–s225) |

The sbatch files and `sbc_worker.sh` `cd` to a work directory
(`~/antiGen-data-revised/work/freq/branching`) that holds the inputs and outputs (`diag/`, `logs/`,
`draws/`); change that path to run elsewhere. Inputs built from GISAID sequences are not in
this repository.

Status (2026-12-04): calibration in progress; the regional model is not yet verified and has
not produced real-data results.

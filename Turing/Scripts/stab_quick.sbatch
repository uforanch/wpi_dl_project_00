#!/bin/bash
#SBATCH --job-name=stab_quick
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=16
#SBATCH --gres=gpu:1
##SBATCH --partition=CHANGE_ME
#SBATCH --mem=32G
#SBATCH --time=2:00:00
#SBATCH --output=slurm-%j.out
#SBATCH --error=slurm-%j.err

# ONE probe setting, for running settings and seeds as parallel short jobs.
#   TAG   = folder name under dsert_stability/<model>/ (end it in _seedN when
#           splitting one setting across jobs by seed; the report merges them)
#   FLAGS = extra probe flags for this setting ("" = current settings)
# Other variables (MODEL, SEEDS, EXPS, FRACS, CKPT_FROM, ...) as in stab_common.sh.
#   sbatch --export=ALL,MODEL=videomae,EXPS=a_imagenet,SEEDS="0 1 2 3",TAG=q_baseline,FLAGS= stab_quick.sbatch

source "$SLURM_SUBMIT_DIR/stab_common.sh"
start_job
TAG="${TAG:?set TAG}"
FLAGS="${FLAGS:-}"
# shellcheck disable=SC2086
run_setting "$TAG" $FLAGS
python probe_report.py "$SWEEP" --logs slurm-*.out

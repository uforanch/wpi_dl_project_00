#!/bin/bash
# Pretrain and test the temporal VideoMAE model (--model videomae_t) once, with
# the best settings from the experiments, using final.sbatch:
#   pretrain  e2d_weighted, encoders at 0.1x learning rate, 2000 steps
#   probe     vs a_imagenet (Kinetics weights) and a_random_init, 10/25/50/100 %
#             labels, --lr 3e-4 --train-fusion --head-convs 1, one seed
#   recon + plot
# Results: dsert_results/final_videomae_t/  -- directly comparable with
# dsert_results/final_videomae/ (same settings, single-frame VideoMAE).
# Run on the LOGIN node from the project folder:
#   bash videomae_t_submit.sh
#   TIME=20:00:00 bash videomae_t_submit.sh      # if 16 h is not enough
set -euo pipefail
TIME="${TIME:-16:00:00}"
for f in final.sbatch run_experiments.py videomae_ae.py videomae_temporal_ae.py; do
    [ -f "$f" ] || { echo "missing $f in $(pwd)" >&2; exit 1; }
done
grep -q '"videomae_t"' run_experiments.py || { echo "run_experiments.py does not know videomae_t (old version)" >&2; exit 1; }
grep -q "num_frames=2):" videomae_ae.py || { echo "videomae_ae.py is an old version (no num_frames)" >&2; exit 1; }
source .venv/bin/activate
python -c "import transformers" 2>/dev/null || { echo "transformers missing: uv sync --extra videomae" >&2; exit 1; }
J=$(sbatch --parsable --time="$TIME" --mem=32G --export="ALL,MODEL=videomae_t" final.sbatch)
echo "videomae_t: job $J -> dsert_results/final_videomae_t/  (log slurm-$J.out)"
cat <<MSG

Check it started properly after ~15 minutes:  tail -3 slurm-$J.out
When done, compare with the single-frame VideoMAE run:
  python seed_table.py dsert_results/final_videomae/probe.csv --cols mAP50 AP50_Vehicle
  python seed_table.py dsert_results/final_videomae_t/probe.csv --cols mAP50 AP50_Vehicle
  cat dsert_results/final_videomae_t/recon.csv
MSG

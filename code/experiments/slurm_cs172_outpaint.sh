#!/bin/bash
#SBATCH --job-name=jigsaw_sd_outpaint
#SBATCH --partition=CS172
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=4
#SBATCH --mem=24G
#SBATCH --time=02:00:00
#SBATCH --output=sd_outpaint_%j.log

export HF_ENDPOINT=https://hf-mirror.com
cd "$(dirname "$0")/.."

python -u experiments/cluster_sd_outpaint.py \
  --suite-root ../data/benchmark_v2/suites/gap_ladder/gap_12 \
  --out-root ../data/benchmark_v2/suites/gap_12_sd_outpainted \
  --pad 6

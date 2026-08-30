#!/bin/bash
# SLURM array-job template for evaluating one model family on MultiBLiMP.
# One array task per checkpoint; %1 keeps tasks sequential on a shared GPU.
#SBATCH --job-name=multiblimp
#SBATCH --partition=<gpu_partition>
#SBATCH --gres=gpu:a100:1
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=8
#SBATCH --mem=80G
#SBATCH --time=24:00:00
#SBATCH --array=0-7%1
#SBATCH --output=logs/eval_%A_%a.log

module purge
module load CUDA/12.1.1
source venv/bin/activate

export HF_HOME="<path_to_hf_cache>"
mkdir -p "$HF_HOME" logs

MODELS=(
    "google/gemma-3-27b-pt" "google/gemma-3-27b-it"
    "google/gemma-3-12b-pt" "google/gemma-3-12b-it"
    "google/gemma-3-4b-pt"  "google/gemma-3-4b-it"
    "google/gemma-3-1b-pt"  "google/gemma-3-1b-it"
)
MODEL=${MODELS[$SLURM_ARRAY_TASK_ID]}

EXTRA_ARGS=()
# apply the chat template for instruction-tuned checkpoints
[[ "$MODEL" == *-it ]] && EXTRA_ARGS+=(--apply_chat_template)

python scripts/eval_tool.py \
    --model "$MODEL" \
    --langs all \
    --methods direct prompt native_prompt meta \
    --output_dir results/gemma3 \
    "${EXTRA_ARGS[@]}"

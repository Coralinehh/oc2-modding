#!/bin/bash
#SBATCH --job-name=oc2_wm_ft
#SBATCH --partition=NV_H100
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=10
#SBATCH --mem=64G
#SBATCH --time=06:00:00
#SBATCH --output=/public_hw/home/cit_zexuanren/project/oc2-modding/rl/runs/slurm_ft_%j.out

# 双源微调脚本（默认从 wm_E7_d256_dyn4/best.pt 出发，50% 主库重放 + 50% 专家补盲库）
# 用法：
#   cd /public_hw/home/cit_zexuanren/project/oc2-modding/rl
#   sbatch scripts/slurm/submit_wm_ft.slurm
#   NAME=wm_E7_ft_v2 LR=1e-4 BB_LR_SCALE=0.3 EPOCHS=10 sbatch scripts/slurm/submit_wm_ft.slurm

set -euo pipefail

RL_DIR=/public_hw/home/cit_zexuanren/project/oc2-modding/rl
PYTHON="$RL_DIR/.venv/bin/python"

NAME=${NAME:-wm_E7_ft}
INIT_FROM=${INIT_FROM:-runs/wm_E7_d256_dyn4/best.pt}
DATASET=${DATASET:-/public_hw/home/cit_zexuanren/project/dataset/oc2_wm_memmap}
EXTRA_DATASET=${EXTRA_DATASET:-/public_hw/home/cit_zexuanren/project/dataset/oc2_wm_expert_memmap}
EXTRA_RATIO=${EXTRA_RATIO:-0.5}

LR=${LR:-1e-4}
BB_LR_SCALE=${BB_LR_SCALE:-0.3}
WD=${WD:-5e-4}
WARMUP_STEPS=${WARMUP_STEPS:-500}
EPOCHS=${EPOCHS:-10}
BS=${BS:-1024}
VAL_MAX_STEPS=${VAL_MAX_STEPS:-250000}
TRAIN_MAX_STEPS=${TRAIN_MAX_STEPS:-}

cd "$RL_DIR"
mkdir -p "runs/$NAME"

echo "=== Host: $(hostname) | Job: ${SLURM_JOB_ID} | 1xH100 | FT: $NAME ==="
echo "=== Init: $INIT_FROM | Base: $DATASET | Extra: $EXTRA_DATASET (ratio=$EXTRA_RATIO) ==="
nvidia-smi --query-gpu=name,memory.total --format=csv,noheader

# 后台每 30 秒记录一次 GPU 负载到 runs/$NAME/gpu_usage.csv，作业结束时自动停止
nvidia-smi \
  --query-gpu=timestamp,index,utilization.gpu,utilization.memory,memory.used,memory.total,power.draw,temperature.gpu \
  --format=csv -l 30 > "runs/$NAME/gpu_usage.csv" &
MON_PID=$!
trap 'kill "$MON_PID" 2>/dev/null || true' EXIT

EXTRA_ARGS=()
if [[ -n "$TRAIN_MAX_STEPS" ]]; then
  EXTRA_ARGS+=(--train-max-steps "$TRAIN_MAX_STEPS")
fi

"$PYTHON" -u scripts/train_wm.py \
  --init-from "$INIT_FROM" \
  --dataset "$DATASET" \
  --extra-dataset "$EXTRA_DATASET" \
  --extra-ratio "$EXTRA_RATIO" \
  --amp bf16 \
  --epochs "$EPOCHS" \
  --batch-size "$BS" \
  --val-ratio 0.15 \
  --val-max-steps "$VAL_MAX_STEPS" \
  --seed 0 \
  --lr "$LR" \
  --backbone-lr-scale "$BB_LR_SCALE" \
  --weight-decay "$WD" \
  --warmup-steps "$WARMUP_STEPS" \
  --log-every 250 \
  --run-dir "runs/$NAME" \
  "${EXTRA_ARGS[@]}"

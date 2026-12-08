#!/bin/bash
#SBATCH --job-name=oc2_bc
#SBATCH --partition=NV_H100
#SBATCH --exclude=gpuh01
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=10
#SBATCH --mem=64G
#SBATCH --time=02:00:00
#SBATCH --output=/public_hw/home/cit_zexuanren/project/oc2-modding/rl/runs/slurm_bc_%j.out

# 离线模仿学习（BC）单卡 H100 脚本
# 默认从 wm_E7_ft/best.pt 热启动骨干；若置空 INIT_BACKBONE="" 则从零训练同规格 OC2Net 对照。
# 用法：
#   cd /public_hw/home/cit_zexuanren/project/oc2-modding/rl
#   sbatch scripts/slurm/submit_bc.slurm
#   NAME=bc_scratch_d256 INIT_BACKBONE="" BB_LR_SCALE=1.0 sbatch scripts/slurm/submit_bc.slurm

set -euo pipefail

RL_DIR=/public_hw/home/cit_zexuanren/project/oc2-modding/rl
PYTHON="$RL_DIR/.venv/bin/python"

NAME=${NAME:-bc_E7ft_bb}
DATASETS=${DATASETS:-/public_hw/home/cit_zexuanren/project/dataset/oc2_bc_fifo_memmap}
EXTRA_DATASETS=${EXTRA_DATASETS:-}
EXTRA_RATIO=${EXTRA_RATIO:-0.5}
FIRE_LOSS_W=${FIRE_LOSS_W:-1.0}
INIT_BACKBONE=${INIT_BACKBONE-runs/wm_E7_ft/best.pt}
INIT_FROM=${INIT_FROM:-}

LR=${LR:-3e-4}
BB_LR_SCALE=${BB_LR_SCALE:-0.3}
FREEZE_EPOCHS=${FREEZE_EPOCHS:-0}
WD=${WD:-5e-4}
WARMUP_STEPS=${WARMUP_STEPS:-300}
EPOCHS=${EPOCHS:-20}
BS=${BS:-1024}
J_POS_W=${J_POS_W:-2.0}
K_POS_W=${K_POS_W:-2.0}
L_POS_W=${L_POS_W:-1.5}

D=${D:-256}
NL=${NL:-4}
H=${H:-8}
FF=${FF:-512}

cd "$RL_DIR"
mkdir -p "runs/$NAME"

echo "=== Host: $(hostname) | Job: ${SLURM_JOB_ID} | 1xH100 | BC: $NAME ==="
echo "=== Datasets: $DATASETS | InitBB: ${INIT_BACKBONE:-<scratch>} | BB_LR_SCALE: $BB_LR_SCALE ==="
nvidia-smi --query-gpu=name,memory.total --format=csv,noheader

nvidia-smi \
  --query-gpu=timestamp,index,utilization.gpu,utilization.memory,memory.used,memory.total,power.draw,temperature.gpu \
  --format=csv -l 30 > "runs/$NAME/gpu_usage.csv" &
MON_PID=$!
trap 'kill "$MON_PID" 2>/dev/null || true' EXIT

EXTRA_ARGS=()
if [[ -n "$INIT_BACKBONE" ]]; then
  EXTRA_ARGS+=(--init-backbone "$INIT_BACKBONE")
elif [[ -n "$INIT_FROM" ]]; then
  EXTRA_ARGS+=(--init-from "$INIT_FROM")
fi
if [[ -n "$EXTRA_DATASETS" ]]; then
  # shellcheck disable=SC2206
  EXTRA_ARGS+=(--extra-dataset $EXTRA_DATASETS --extra-ratio "$EXTRA_RATIO")
fi

# shellcheck disable=SC2086
"$PYTHON" -u scripts/train_bc.py \
  --dataset $DATASETS \
  --device cuda \
  --amp bf16 \
  --epochs "$EPOCHS" \
  --batch-size "$BS" \
  --val-ratio 0.15 \
  --seed 0 \
  --lr "$LR" \
  --backbone-lr-scale "$BB_LR_SCALE" \
  --freeze-backbone-epochs "$FREEZE_EPOCHS" \
  --weight-decay "$WD" \
  --warmup-steps "$WARMUP_STEPS" \
  --j-pos-weight "$J_POS_W" \
  --k-pos-weight "$K_POS_W" \
  --l-pos-weight "$L_POS_W" \
  --fire-loss-weight "$FIRE_LOSS_W" \
  --d-model "$D" \
  --n-layers "$NL" \
  --n-heads "$H" \
  --d-ff "$FF" \
  --log-every 250 \
  --run-dir "runs/$NAME" \
  "${EXTRA_ARGS[@]}"

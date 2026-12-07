#!/bin/bash
#SBATCH --job-name=oc2_wm_1g
#SBATCH --partition=NV_H100
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=10
#SBATCH --mem=64G
#SBATCH --time=14:00:00
#SBATCH --output=/public_hw/home/cit_zexuanren/project/oc2-modding/rl/runs/slurm_1g_%j.out

# 用法（默认单卡精训 E7_d256_dyn4 16 轮，可通过环境变量覆写任意超参）：
#   cd /public_hw/home/cit_zexuanren/project/oc2-modding/rl
#   sbatch scripts/slurm/submit_wm_single.slurm
#   NAME=wm_custom D=256 BB=4 DYN=4 H=8 FF=512 LR=2.5e-4 WD=5e-4 EPOCHS=16 sbatch scripts/slurm/submit_wm_single.slurm

set -euo pipefail

RL_DIR=/public_hw/home/cit_zexuanren/project/oc2-modding/rl
DATASET=/public_hw/home/cit_zexuanren/project/dataset/oc2_wm_memmap
PYTHON="$RL_DIR/.venv/bin/python"

NAME=${NAME:-wm_E7_d256_dyn4}
D=${D:-256}
BB=${BB:-4}
DYN=${DYN:-4}
H=${H:-8}
FF=${FF:-512}
LR=${LR:-2.5e-4}
WD=${WD:-5e-4}
EPOCHS=${EPOCHS:-16}
BS=${BS:-1024}

cd "$RL_DIR"
mkdir -p "runs/$NAME"

echo "=== Host: $(hostname) | Job: ${SLURM_JOB_ID} | 1xH100 | Exp: $NAME ==="
nvidia-smi --query-gpu=name,memory.total --format=csv,noheader

# 后台每 30 秒记录一次 GPU 负载到 runs/$NAME/gpu_usage.csv，作业结束时自动停止
nvidia-smi \
  --query-gpu=timestamp,index,utilization.gpu,utilization.memory,memory.used,memory.total,power.draw,temperature.gpu \
  --format=csv -l 30 > "runs/$NAME/gpu_usage.csv" &
MON_PID=$!
trap 'kill "$MON_PID" 2>/dev/null || true' EXIT

"$PYTHON" -u scripts/train_wm.py \
  --dataset "$DATASET" \
  --amp bf16 \
  --epochs "$EPOCHS" \
  --batch-size "$BS" \
  --val-ratio 0.15 \
  --val-max-steps 300000 \
  --seed 0 \
  --lr "$LR" \
  --weight-decay "$WD" \
  --d-model "$D" \
  --backbone-layers "$BB" \
  --dyn-layers "$DYN" \
  --n-heads "$H" \
  --d-ff "$FF" \
  --log-every 500 \
  --run-dir "runs/$NAME"

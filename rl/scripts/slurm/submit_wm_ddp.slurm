#!/bin/bash
#SBATCH --job-name=oc2_wm_ddp
#SBATCH --partition=NV_H100
#SBATCH --gres=gpu:4
#SBATCH --cpus-per-task=40
#SBATCH --mem=256G
#SBATCH --time=06:00:00
#SBATCH --output=/public_hw/home/cit_zexuanren/project/oc2-modding/rl/runs/slurm_ddp_%j.out

# 用法（默认精训 Wide256，也可通过环境变量覆写任意结构参数）：
#   cd /public_hw/home/cit_zexuanren/project/oc2-modding/rl
#   mkdir -p runs
#   sbatch scripts/slurm/submit_wm_ddp.slurm
#   NAME=wm_large D=256 BB=6 DYN=3 H=8 FF=512 LR=3e-4 EPOCHS=15 sbatch scripts/slurm/submit_wm_ddp.slurm

set -euo pipefail

RL_DIR=/public_hw/home/cit_zexuanren/project/oc2-modding/rl
DATASET=/public_hw/home/cit_zexuanren/project/dataset/oc2_wm_memmap
TORCHRUN="$RL_DIR/.venv/bin/torchrun"

NAME=${NAME:-wm_ddp_d256}
D=${D:-256}
BB=${BB:-4}
DYN=${DYN:-2}
H=${H:-8}
FF=${FF:-512}
LR=${LR:-4e-4}
WD=${WD:-5e-4}
EPOCHS=${EPOCHS:-12}
BS=${BS:-1024}

cd "$RL_DIR"
mkdir -p runs

echo "=== Host: $(hostname) | Job: ${SLURM_JOB_ID} | 4xH100 DDP | Exp: $NAME ==="
nvidia-smi --query-gpu=name,memory.total --format=csv,noheader

MASTER_PORT=$((29500 + SLURM_JOB_ID % 1000))

"$TORCHRUN" --standalone --nproc_per_node=4 --master_port="$MASTER_PORT" \
  scripts/train_wm.py \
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
  --log-every 200 \
  --run-dir "runs/$NAME"

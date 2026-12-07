#!/bin/bash
#SBATCH --job-name=oc2_wm_arr
#SBATCH --partition=NV_H100
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=10
#SBATCH --mem=64G
#SBATCH --time=08:00:00
#SBATCH --array=0-5
#SBATCH --output=/public_hw/home/cit_zexuanren/project/oc2-modding/rl/runs/slurm_%A_%a.out

# 用法：
#   cd /public_hw/home/cit_zexuanren/project/oc2-modding/rl
#   mkdir -p runs
#   sbatch scripts/slurm/submit_wm_array.slurm
#
# 说明：
# - 在 NV_H100 分区并行提交 6 组网络结构对比实验（每组 1×H100 + 10 CPU + 64G RAM）
# - 千万步数据集每 epoch 约 8,300 梯度步（bs=1024），8 epochs ≈ 66,500 梯度步

set -euo pipefail

RL_DIR=/public_hw/home/cit_zexuanren/project/oc2-modding/rl
DATASET=/public_hw/home/cit_zexuanren/project/dataset/oc2_wm_memmap
PYTHON="$RL_DIR/.venv/bin/python"

cd "$RL_DIR"
mkdir -p runs

# 6 组控制变量实验：run_name d bb dyn h ff lr wd
EXPS=(
  "wm_E0_base  128 4 2 4 256 3e-4 1e-4"
  "wm_E1_h8    128 4 2 8 256 3e-4 1e-4"
  "wm_E2_dyn4  128 4 4 4 256 3e-4 1e-4"
  "wm_E3_bb6   128 6 2 4 256 3e-4 1e-4"
  "wm_E4_d192  192 4 2 6 384 2e-4 3e-4"
  "wm_E5_d256  256 4 2 8 512 2e-4 1e-3"
)

read -r NAME D BB DYN H FF LR WD <<< "${EXPS[$SLURM_ARRAY_TASK_ID]}"

echo "=== Host: $(hostname) | Job: ${SLURM_JOB_ID}_${SLURM_ARRAY_TASK_ID} | Exp: $NAME ==="
nvidia-smi --query-gpu=name,memory.total --format=csv,noheader

"$PYTHON" -u scripts/train_wm.py \
  --dataset "$DATASET" \
  --amp bf16 \
  --epochs 8 \
  --batch-size 1024 \
  --val-ratio 0.15 \
  --val-max-steps 200000 \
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

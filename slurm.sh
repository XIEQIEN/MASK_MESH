#!/bin/bash
# =============================================================================
# Masked Mesh AutoEncoder - SLURM集群提交脚本
# =============================================================================
# 用法: sbatch slurm.sh
# =============================================================================

#SBATCH --job-name=masked_mesh
#SBATCH --partition=gpu
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=8
#SBATCH --gres=gpu:1
#SBATCH --mem=64G
#SBATCH --time=24:00:00
#SBATCH --output=logs/slurm_%j.out
#SBATCH --error=logs/slurm_%j.err

# 加载环境
module load cuda/11.8
module load anaconda3

# 激活conda环境
source activate masked_mesh

# 设置路径
export DATA_ROOT="/path/to/HCP_data"
export OUTPUT_DIR="data/processed"
export RESULTS_DIR="results"
export CONFIG_PATH="configs/config.yaml"

# 创建日志目录
mkdir -p logs

# 打印环境信息
echo "Job ID: $SLURM_JOB_ID"
echo "Node: $SLURM_NODELIST"
echo "GPU: $(nvidia-smi --query-gpu=name --format=csv,noheader)"
echo "Python: $(which python)"
echo "PyTorch version: $(python -c 'import torch; print(torch.__version__)')"
echo "CUDA available: $(python -c 'import torch; print(torch.cuda.is_available())')"

# 运行训练
echo ""
echo "Starting training..."
python train/train.py --config ${CONFIG_PATH}

# 运行推理
echo ""
echo "Starting inference..."
LATEST_RUN=$(ls -td ${RESULTS_DIR}/run_* | head -1)
python infer/infer.py \
    --checkpoint "${LATEST_RUN}/best.pth" \
    --pooling_maps "${OUTPUT_DIR}/pooling_maps.npz" \
    --npz_dir "${OUTPUT_DIR}" \
    --output_dir "${RESULTS_DIR}/inference" \
    --norm_stats "${LATEST_RUN}/normalization_stats.npz"

echo ""
echo "Job completed!"

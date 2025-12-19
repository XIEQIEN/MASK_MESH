
set -e

# 配置
CONFIG_PATH=${CONFIG_PATH:-"configs/config.yaml"}
DATA_ROOT=${DATA_ROOT:-"E:/HCP_new_data"}
OUTPUT_DIR=${OUTPUT_DIR:-"data/processed"}
RESULTS_DIR=${RESULTS_DIR:-"results"}

# 打印帮助
print_help() {
    echo "Masked Mesh AutoEncoder - Run Script"
    echo ""
    echo "Usage: bash run.sh [command]"
    echo ""
    echo "Commands:"
    echo "  preprocess  - Run preprocessing pipeline"
    echo "  train       - Train the model"
    echo "  infer       - Run inference"
    echo "  eval        - Evaluate results"
    echo "  all         - Run complete pipeline"
    echo ""
    echo "Environment variables:"
    echo "  CONFIG_PATH  - Path to config file (default: configs/config.yaml)"
    echo "  DATA_ROOT    - Path to raw HCP data"
    echo "  OUTPUT_DIR   - Path for processed data"
    echo "  RESULTS_DIR  - Path for results"
    echo ""
}

# 预处理
run_preprocess() {
    echo "Running preprocessing..."
    
    # Step 1: Extract features
    python preprocess/extract_features.py \
        --data_root "${DATA_ROOT}" \
        --output_dir "${OUTPUT_DIR}/raw"
    
    # Step 2: Resample
    python preprocess/resample_to_40962.py \
        --input_dir "${OUTPUT_DIR}/raw" \
        --output_dir "${OUTPUT_DIR}" \
        --target_vertices 40962
    
    # Step 3: Build index
    python preprocess/build_index.py \
        --npz_dir "${OUTPUT_DIR}" \
        --output_dir "${OUTPUT_DIR}"
    
    # Step 4: Build pooling maps
    FIRST_NPZ=$(ls ${OUTPUT_DIR}/*.npz | head -1)
    python preprocess/build_pooling_maps.py \
        --template_npz "${FIRST_NPZ}" \
        --output "${OUTPUT_DIR}/pooling_maps.npz"
    
    echo "Preprocessing completed!"
}

# 训练
run_train() {
    echo "Running training..."
    python train/train.py --config "${CONFIG_PATH}"
    echo "Training completed!"
}

# 推理
run_infer() {
    echo "Running inference..."
    
    # 找到最新的checkpoint
    LATEST_RUN=$(ls -td ${RESULTS_DIR}/run_* 2>/dev/null | head -1)
    
    if [ -z "$LATEST_RUN" ]; then
        echo "Error: No training run found in ${RESULTS_DIR}"
        exit 1
    fi
    
    python infer/infer.py \
        --checkpoint "${LATEST_RUN}/best.pth" \
        --pooling_maps "${OUTPUT_DIR}/pooling_maps.npz" \
        --npz_dir "${OUTPUT_DIR}" \
        --output_dir "${RESULTS_DIR}/inference" \
        --norm_stats "${LATEST_RUN}/normalization_stats.npz"
    
    echo "Inference completed!"
}

# 评估
run_eval() {
    echo "Running evaluation..."
    python eval/eval.py \
        --scores_csv "${RESULTS_DIR}/inference/all_subjects_roi_scores.csv" \
        --output_dir "${RESULTS_DIR}/evaluation"
    echo "Evaluation completed!"
}

# 主入口
case "$1" in
    preprocess)
        run_preprocess
        ;;
    train)
        run_train
        ;;
    infer)
        run_infer
        ;;
    eval)
        run_eval
        ;;
    all)
        run_preprocess
        run_train
        run_infer
        run_eval
        ;;
    help|--help|-h)
        print_help
        ;;
    *)
        echo "Unknown command: $1"
        print_help
        exit 1
        ;;
esac

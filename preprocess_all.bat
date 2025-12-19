@echo off
REM ============================================================
REM 完整数据预处理流程
REM 处理 1071 个 HCP 被试
REM 预计时间: 约 2.5 小时
REM ============================================================

set PYTHON=E:\conda_envs\gantry\python.exe
set PROJECT=E:\20251018project\Masked_Mesh

echo ============================================================
echo Step 1: 批量预处理 HCP 数据
echo 从 164k 顶点提取特征并重采样到 40962 顶点
echo ============================================================
%PYTHON% %PROJECT%\preprocess\batch_preprocess.py ^
    --data_root E:\HCP_new_data ^
    --output_dir %PROJECT%\data\processed_full ^
    --n_workers 1 ^
    --resume

echo.
echo ============================================================
echo Step 2: 构建数据集索引
echo ============================================================
%PYTHON% %PROJECT%\preprocess\build_index.py ^
    --npz_dir %PROJECT%\data\processed_full ^
    --train_ratio 0.7 ^
    --val_ratio 0.15 ^
    --test_ratio 0.15 ^
    --seed 42

echo.
echo ============================================================
echo 预处理完成！
echo 下一步: 运行训练
echo   %PYTHON% %PROJECT%\train\train.py --config %PROJECT%\configs\config_full_1071.yaml
echo ============================================================

pause

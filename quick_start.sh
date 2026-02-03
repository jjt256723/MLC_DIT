#!/bin/bash
# Quick Start Script for MLC_New_Arch with Precomputed DC-AE Latents
# 快速启动脚本 - 使用预处理的 DC-AE Latents

set -e  # 遇到错误立即退出

echo "========================================================================"
echo "MLC_New_Arch 快速启动脚本"
echo "使用预处理的 DC-AE Latents 进行训练"
echo "========================================================================"
echo ""

# 项目根目录
PROJECT_ROOT="/disk/disk1/jjt/MLC_New_Arch"
cd "$PROJECT_ROOT"

echo "[步骤 1/4] 检查路径配置..."
python check_paths.py
if [ $? -ne 0 ]; then
    echo ""
    echo "❌ 路径检查失败，请先修复配置问题"
    exit 1
fi
echo ""

echo "[步骤 2/4] 测试数据集加载..."
python test_dataset.py
if [ $? -ne 0 ]; then
    echo ""
    echo "❌ 数据集测试失败，请检查 latents 文件"
    exit 1
fi
echo ""

echo "[步骤 3/4] 检查配置文件..."
CONFIG_FILE="configs/config_latents.yaml"
if [ ! -f "$CONFIG_FILE" ]; then
    echo "❌ 配置文件不存在: $CONFIG_FILE"
    exit 1
fi
echo "✓ 配置文件存在: $CONFIG_FILE"
echo ""

echo "[步骤 4/4] 开始训练..."
echo "使用配置: $CONFIG_FILE"
echo ""
echo "按 Ctrl+C 可以随时停止训练"
echo "========================================================================"
echo ""

# 开始训练
python train.py --config "$CONFIG_FILE"

echo ""
echo "========================================================================"
echo "训练完成！"
echo "========================================================================"

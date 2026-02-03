#!/bin/bash

# =============================================================================
# MLC_DIT V2 双卡训练启动脚本
# =============================================================================
# 用途: 使用 GPU 0 和 GPU 1 训练改进的 V2 模型
# 特性:
#   - 自动创建日志目录
#   - 保存训练日志
#   - 支持从 checkpoint 恢复
#   - 显示训练配置摘要
# =============================================================================

set -e  # 遇到错误立即退出

# 颜色输出
RED='\033[0;31m'
GREEN='\033[0;32m'
YELLOW='\033[1;33m'
BLUE='\033[0;34m'
NC='\033[0m' # No Color

echo -e "${BLUE}==============================================================================${NC}"
echo -e "${BLUE}   MLC_DIT V2 双卡训练启动器${NC}"
echo -e "${BLUE}==============================================================================${NC}"

# =============================================================================
# 配置参数
# =============================================================================

# GPU 设置
GPU_IDS="0,1"
NUM_PROCESSES=2

# 训练配置
CONFIG_FILE="configs/config_latents_v2.yaml"
SEED=42

# 日志设置
LOG_DIR="logs"
TIMESTAMP=$(date +%Y%m%d_%H%M%S)
LOG_FILE="${LOG_DIR}/training_v2_dual_gpu_${TIMESTAMP}.log"

# Checkpoint 恢复（可选）
RESUME_CHECKPOINT=""  # 留空表示从头训练
# 例如: RESUME_CHECKPOINT="outputs/dc_ae_dit_latents_v2_color_fix/checkpoint-50"

# =============================================================================
# 参数解析（支持命令行参数）
# =============================================================================

while [[ $# -gt 0 ]]; do
    case $1 in
        --resume)
            RESUME_CHECKPOINT="$2"
            shift 2
            ;;
        --gpus)
            GPU_IDS="$2"
            shift 2
            ;;
        --config)
            CONFIG_FILE="$2"
            shift 2
            ;;
        --seed)
            SEED="$2"
            shift 2
            ;;
        *)
            echo -e "${RED}Unknown option: $1${NC}"
            echo "Usage: $0 [--resume CHECKPOINT] [--gpus 0,1] [--config FILE] [--seed NUM]"
            exit 1
            ;;
    esac
done

# =============================================================================
# 环境检查
# =============================================================================

echo -e "\n${YELLOW}[1/5] 检查环境...${NC}"

# 检查配置文件
if [ ! -f "$CONFIG_FILE" ]; then
    echo -e "${RED}错误: 配置文件不存在: $CONFIG_FILE${NC}"
    exit 1
fi
echo -e "${GREEN}✓${NC} 配置文件: $CONFIG_FILE"

# 检查 GPU
IFS=',' read -ra GPU_ARRAY <<< "$GPU_IDS"
NUM_GPUS=${#GPU_ARRAY[@]}

if [ $NUM_GPUS -ne $NUM_PROCESSES ]; then
    echo -e "${YELLOW}警告: GPU 数量 ($NUM_GPUS) 与进程数 ($NUM_PROCESSES) 不匹配${NC}"
    NUM_PROCESSES=$NUM_GPUS
fi

echo -e "${GREEN}✓${NC} 使用 GPU: $GPU_IDS (共 $NUM_GPUS 张)"

# 检查 GPU 可用性
export CUDA_VISIBLE_DEVICES=$GPU_IDS
nvidia-smi --query-gpu=index,name,memory.total,memory.free --format=csv,noheader 2>/dev/null || {
    echo -e "${RED}错误: 无法访问 GPU，请检查 nvidia-smi${NC}"
    exit 1
}

# 检查 Python 环境
if ! command -v python &> /dev/null; then
    echo -e "${RED}错误: Python 未安装${NC}"
    exit 1
fi
echo -e "${GREEN}✓${NC} Python 版本: $(python --version)"

# 检查 accelerate
if ! python -c "import accelerate" 2>/dev/null; then
    echo -e "${RED}错误: accelerate 未安装${NC}"
    echo -e "${YELLOW}请运行: pip install accelerate${NC}"
    exit 1
fi
echo -e "${GREEN}✓${NC} Accelerate 已安装"

# =============================================================================
# 创建日志目录
# =============================================================================

echo -e "\n${YELLOW}[2/5] 创建日志目录...${NC}"
mkdir -p "$LOG_DIR"
echo -e "${GREEN}✓${NC} 日志将保存到: $LOG_FILE"

# =============================================================================
# 显示训练配置
# =============================================================================

echo -e "\n${YELLOW}[3/5] 训练配置摘要:${NC}"
echo -e "  配置文件: ${BLUE}$CONFIG_FILE${NC}"
echo -e "  GPU 设置: ${BLUE}$GPU_IDS${NC}"
echo -e "  进程数: ${BLUE}$NUM_PROCESSES${NC}"
echo -e "  随机种子: ${BLUE}$SEED${NC}"

# 从配置文件读取关键参数（需要 Python）
echo -e "\n  关键参数:"
python - <<EOF
import yaml
try:
    with open('$CONFIG_FILE', 'r') as f:
        cfg = yaml.safe_load(f)
    print(f"    VAE Scale Factor: \033[0;34m{cfg['model'].get('vae_scale_factor', 'N/A')}\033[0m")
    print(f"    Batch Size (per GPU): \033[0;34m{cfg['train'].get('batch_size', 'N/A')}\033[0m")
    print(f"    Total Batch Size: \033[0;34m{cfg['train'].get('batch_size', 0) * $NUM_PROCESSES}\033[0m")
    print(f"    Learning Rate: \033[0;34m{cfg['train'].get('lr', 'N/A')}\033[0m")
    print(f"    Epochs: \033[0;34m{cfg['train'].get('epochs', 'N/A')}\033[0m")
    print(f"    Noise Offset: \033[0;34m{cfg['train'].get('noise_offset', 'N/A')}\033[0m")
    print(f"    Min-SNR Weighting: \033[0;34m{cfg['train'].get('use_min_snr_weighting', False)}\033[0m")
    print(f"    Color Loss: \033[0;34m{cfg['train'].get('use_color_loss', False)}\033[0m")
except Exception as e:
    print(f"\033[0;31m  无法读取配置: {e}\033[0m")
EOF

if [ -n "$RESUME_CHECKPOINT" ]; then
    echo -e "\n  ${YELLOW}从 Checkpoint 恢复: $RESUME_CHECKPOINT${NC}"
    if [ ! -d "$RESUME_CHECKPOINT" ]; then
        echo -e "${RED}错误: Checkpoint 目录不存在: $RESUME_CHECKPOINT${NC}"
        exit 1
    fi
else
    echo -e "\n  ${GREEN}从头开始训练${NC}"
fi

# =============================================================================
# 确认开始
# =============================================================================

echo -e "\n${YELLOW}[4/5] 准备启动训练...${NC}"
echo -e "${YELLOW}按 Ctrl+C 取消，或等待 5 秒自动开始...${NC}"
for i in {5..1}; do
    echo -ne "\r${YELLOW}倒计时: $i 秒${NC}  "
    sleep 1
done
echo -e "\n"

# =============================================================================
# 启动训练
# =============================================================================

echo -e "${GREEN}==============================================================================${NC}"
echo -e "${GREEN}[5/5] 开始训练...${NC}"
echo -e "${GREEN}==============================================================================${NC}\n"

# 构建命令
TRAIN_CMD="accelerate launch \
    --num_processes $NUM_PROCESSES \
    --mixed_precision fp16 \
    train_v2.py \
    --config $CONFIG_FILE \
    --seed $SEED"

# 添加 resume 参数（如果有）
if [ -n "$RESUME_CHECKPOINT" ]; then
    TRAIN_CMD="$TRAIN_CMD --resume_from_checkpoint $RESUME_CHECKPOINT"
fi

# 显示完整命令
echo -e "${BLUE}执行命令:${NC}"
echo -e "${BLUE}CUDA_VISIBLE_DEVICES=$GPU_IDS $TRAIN_CMD${NC}\n"

# 执行训练并保存日志
export CUDA_VISIBLE_DEVICES=$GPU_IDS

# 使用 tee 同时输出到终端和文件
$TRAIN_CMD 2>&1 | tee "$LOG_FILE"

# 捕获退出状态
TRAIN_EXIT_CODE=${PIPESTATUS[0]}

# =============================================================================
# 训练完成
# =============================================================================

echo -e "\n${BLUE}==============================================================================${NC}"
if [ $TRAIN_EXIT_CODE -eq 0 ]; then
    echo -e "${GREEN}✓ 训练完成！${NC}"
    echo -e "${GREEN}日志保存在: $LOG_FILE${NC}"

    # 查找最新的 checkpoint
    OUTPUT_DIR=$(python - <<EOF
import yaml
with open('$CONFIG_FILE', 'r') as f:
    cfg = yaml.safe_load(f)
print(f"{cfg['project']['output_dir']}/{cfg['project']['run_name']}")
EOF
)

    if [ -d "$OUTPUT_DIR" ]; then
        LATEST_CHECKPOINT=$(ls -td "$OUTPUT_DIR"/checkpoint-* 2>/dev/null | head -1)
        if [ -n "$LATEST_CHECKPOINT" ]; then
            echo -e "${GREEN}最新 checkpoint: $LATEST_CHECKPOINT${NC}"
        fi
    fi
else
    echo -e "${RED}✗ 训练失败（退出代码: $TRAIN_EXIT_CODE）${NC}"
    echo -e "${RED}请检查日志: $LOG_FILE${NC}"
fi
echo -e "${BLUE}==============================================================================${NC}"

exit $TRAIN_EXIT_CODE

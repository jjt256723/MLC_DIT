#!/bin/bash

# =================================================================
# Single GPU Training Script for MLC_New_Arch
# =================================================================

# 1. Set the GPU index you want to use (e.g., 0 for the first GPU)
export CUDA_VISIBLE_DEVICES=1
export NCCL_P2P_DISABLE="1"
export NCCL_IB_DISABLE="1"

echo "Starting training on GPU: $CUDA_VISIBLE_DEVICES"

# 2. Define Python interpreter path
# Ensure you have activated the 'sana' environment: conda activate sana
PYTHON_BIN="python"

# 3. Run the training command
# We run train.py directly. The 'accelerate' library inside the script
# will automatically detect it's running as a single process.
$PYTHON_BIN train.py \
    --config configs/config_latents.yaml \
    --resume_from_checkpoint /disk/disk1/jjt/MLC_DIT/configs/outputs/dc_ae_dit_latents_v1/checkpoint-20

# Note: If you want to debug with specific arguments, add them above.
# e.g. --config configs/config_debug.yaml

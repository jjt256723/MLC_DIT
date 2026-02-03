#!/bin/bash

# =================================================================
# Multi-GPU (DDP) Training Script for MLC_New_Arch
# =================================================================

# 1. Set the GPU indices you want to use
export CUDA_VISIBLE_DEVICES=0,1

# NCCL settings (Keep these if you had issues with P2P/IB before)
export NCCL_P2P_DISABLE="1"
export NCCL_IB_DISABLE="1"

echo "Starting distributed training on GPUs: $CUDA_VISIBLE_DEVICES"

# 2. Run the training command using accelerate launch
# --multi_gpu: Enable multi-gpu
# --num_processes 2: Use 2 GPUs
# --main_process_port: Specific port to avoid conflicts
accelerate launch --multi_gpu --num_processes 2 --main_process_port 29500 train.py \
    --config configs/config_latents.yaml \
    --resume_from_checkpoint /disk/disk1/jjt/MLC_DIT/configs/outputs/dc_ae_dit_latents_v1/checkpoint-39

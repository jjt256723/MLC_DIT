#!/bin/bash
# 在 GPU 1 上训练

export CUDA_VISIBLE_DEVICES=1
export NCCL_P2P_DISABLE="1"
export NCCL_IB_DISABLE="1"

python train.py --config configs/config_latents.yaml

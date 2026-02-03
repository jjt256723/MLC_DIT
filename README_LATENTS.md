# 使用预处理 DC-AE Latents 的训练指南

## 概述

本项目已优化为直接使用预处理的 DC-AE latents，而不是在训练时实时进行图像编码。这样可以：
- **显著加快训练速度**（不需要每次都跑 DC-AE encoder）
- **节省 GPU 显存**（不需要在训练时加载 DC-AE 模型）
- **提高数据加载效率**（直接读取 .npy 文件）

## 目录结构

```
jjt/
├── data/
│   ├── dcae_latents/           # 预处理的 DC-AE latents
│   │   ├── train_texture/      # 训练集 latents (.npy 文件)
│   │   ├── test_texture/       # 测试集 latents (.npy 文件)
│   │   ├── train_densepose/    # 训练集 densepose
│   │   ├── test_densepose/     # 测试集 densepose
│   │   ├── train_highres/      # 原始训练图像
│   │   ├── test_highres/       # 原始测试图像
│   │   ├── train.csv           # 训练对列表
│   │   └── test.csv            # 测试对列表
│   └── ...
└── MLC_New_Arch/
    ├── datasets/
    │   ├── deepfashion.py              # 原始数据集（实时编码）
    │   └── deepfashion_latents.py      # 新数据集（使用预处理 latents）
    ├── configs/
    │   ├── config.yaml                 # 原始配置
    │   └── config_latents.yaml         # 优化配置（使用 latents）
    └── train.py                        # 训练脚本（已优化）
```

## 数据格式

### Latents 文件格式
- **文件类型**: `.npy` (NumPy 数组)
- **Shape**: `(32, 16, 16)` 
  - 32 个通道（DC-AE 特征维度）
  - 16×16 空间分辨率（512÷32=16）
- **命名规则**: 与原始图像名称对应，但扩展名为 `.npy`
  
  例如: 
  ```
  fashionMENDenimid0000008001_1front.jpg  →  fashionMENDenimid0000008001_1front.npy
  ```

### 数据集组织
```
dcae_latents/
├── train_texture/
│   ├── fashionMENDenimid0000008001_1front.npy
│   ├── fashionMENDenimid0000008001_2side.npy
│   └── ...
└── test_texture/
    ├── fashionMENDenimid0000008002_1front.npy
    └── ...
```

## 配置文件说明

### `config_latents.yaml`

```yaml
paths:
    data_root: "/disk/disk1/jjt/data"              # 原始数据根目录
    dcae_latents_root: "/disk/disk1/jjt/data/dcae_latents"  # latents 目录

model:
    vae_scale_factor: 0.41407  # DC-AE latents 缩放因子（根据你的 DC-AE 调整）

train:
    batch_size: 16  # 可以比原来更大（因为不需要实时编码）
    num_workers: 8  # 增加数据加载线程
```

## 使用方法

### 1. 训练

```bash
cd /disk/disk1/jjt/MLC_New_Arch

# 使用优化配置训练
python train.py --config configs/config_latents.yaml
```

### 2. 代码变化说明

#### 数据集类（`PisTrainDeepFashionLatents`）
```python
# 旧方式：实时编码
with torch.no_grad():
    _, latents = model.autoencoder(imgs_gt)
    latents = latents * scale_factor

# 新方式：直接加载
latents = batch['latents_tgt']  # 已经是预处理好的 latents
latents = latents * scale_factor
```

#### 训练循环
```python
# 不再需要：
# - 加载目标图像 (imgs_gt)
# - 运行 DC-AE encoder
# - 占用额外显存

# 只需要：
latents = batch['latents_tgt']  # 直接从数据集获取
noise = torch.randn_like(latents)
timesteps = torch.randint(0, 1000, (bsz,), device=latents.device)
noisy_latents = scheduler.add_noise(latents, noise, timesteps)
# ... 继续训练
```

### 3. 推理

推理时仍需要 DC-AE decoder 来将生成的 latents 解码为图像：

```python
# 生成 latents
generated_latents = model.generate(...)

# 解码为图像（需要 DC-AE decoder）
with torch.no_grad():
    generated_image = model.autoencoder.decode(generated_latents)
```

## 性能对比

| 指标 | 原始方法（实时编码） | 优化方法（预处理 latents） |
|------|---------------------|---------------------------|
| **训练速度** | 1.0x | ~1.5-2.0x |
| **GPU 显存** | 需要加载 DC-AE | 节省 DC-AE 显存 |
| **Batch Size** | 8-16 | 16-32+ |
| **数据加载** | 加载 RGB 图像 | 加载 .npy 文件（更快） |

## 注意事项

### 1. DC-AE Scale Factor
- 确保 `vae_scale_factor` 与你预处理时使用的值一致
- 如果不确定，可以计算训练集 latents 的标准差来确定

### 2. 磁盘空间
- Latents 文件会占用一定磁盘空间
- 每个 latent: `32 × 16 × 16 × 4 bytes ≈ 32 KB`
- 10万张图像 ≈ 3.2 GB

### 3. 数据完整性
- 确保所有训练图像都有对应的 latent 文件
- 如果缺失，数据集会返回零张量并打印警告

### 4. 推理时的 DC-AE
- 训练时不需要 DC-AE encoder
- 推理时仍需要 DC-AE decoder
- 可以只加载 decoder 部分来节省显存

## 调试和验证

### 检查 latents 是否正确加载
```python
from MLC_New_Arch.datasets import PisTrainDeepFashionLatents

dataset = PisTrainDeepFashionLatents(
    data_root="/disk/disk1/jjt/data",
    latents_root="/disk/disk1/jjt/data/dcae_latents",
    pose_img_size=[512, 512],
    cond_img_size=[256, 256]
)

# 测试加载
sample = dataset[0]
print("Latents shape:", sample['latents_tgt'].shape)  # 应该是 (32, 16, 16)
print("Condition shape:", sample['img_cond'].shape)    # 应该是 (3, 256, 256)
print("Pose shape:", sample['pose_img_tgt'].shape)     # 应该是 (3, 512, 512)
```

### 验证 latents 数值范围
```python
import numpy as np
import glob

latent_files = glob.glob("/disk/disk1/jjt/data/dcae_latents/train_texture/*.npy")
latents = [np.load(f) for f in latent_files[:100]]
latents = np.stack(latents)

print("Mean:", latents.mean())
print("Std:", latents.std())
print("Min:", latents.min())
print("Max:", latents.max())

# 理想情况下，应该接近标准正态分布
# Mean ≈ 0, Std ≈ 1
```

## 常见问题

**Q: 训练时报错 "Latent file not found"？**
A: 检查 `config_latents.yaml` 中的 `dcae_latents_root` 路径是否正确，确保对应的 .npy 文件存在。

**Q: 可以混用原始数据集和 latents 数据集吗？**
A: 不建议。建议完全使用 latents 数据集以获得最佳性能。

**Q: 如何生成 latents 文件？**
A: 需要运行 DC-AE encoder 对所有图像进行预处理。参考你的 DC-AE 预处理脚本。

**Q: latents 的 scale factor 怎么确定？**
A: 计算训练集所有 latents 的标准差，scale_factor = 1 / std。目标是让 latents 方差接近 1。

## 下一步优化

- [ ] 添加数据增强（如果需要）
- [ ] 实现分布式训练支持
- [ ] 添加更详细的验证指标
- [ ] 优化 DataLoader 的预取策略
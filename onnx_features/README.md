# onnx_features —— PatchCore 特征提取 ONNX 导出（供 C++/TensorRT 部署）

把 `lib/patch_core.py` 的中间特征提取固化成本地 ONNX，便于脱离 PyTorch，
丢给 C++ / TensorRT 推理。特征提取链路与 lib 严格一致（已用
`verify_export.py` 逐项验证，max_abs_diff ≈ 1e-5）。

## 文件清单

| 文件 | 说明 |
|------|------|
| `export_features.py` | 导出脚本（自包含，无需 import lib） |
| `verify_export.py`   | 与 lib 数值一致性验证 |
| `checkpoints/export_features.onnx` | backbone 多输出：layer2 + layer3 原始特征图 |
| `checkpoints/export_patch.onnx`    | 完整 patch 特征 [1,784,1536] |

## 使用方法

```bash
# 导出（需 torchvision + onnx + onnxscript，selfpatchcore 环境已装好）
python export_features.py --outdir checkpoints

# 验证与 lib 一致性
python verify_export.py --onnx_dir checkpoints
```

## 两个模型各自的用途

### 1) export_features.onnx —— 中间特征层（推荐 C++ 灵活性最高）

```
输入:    input    : [1, 3, 224, 224]   ImageNet 归一化
输出:    layer2   : [1, 512, 28, 28]    WideResNet50.layer2[-1] 特征图
         layer3   : [1, 1024, 14, 14]   WideResNet50.layer3[-1] 特征图
```

对应 lib 的 hook 截获的是 layer2[-1] / layer3[-1] 这两个主干位置。C++ 侧拿到
这两张特征图后，可以自由选择后续处理。若你想在 TRT 里只导入 backbone、
在 C++ 自己写下游，就用这个。

### 2) export_patch.onnx —— 端到端 patch 特征

```
输入:    input : [1, 3, 224, 224]
输出:    patch : [1, 784, 1536]     每行=一个 patch 的 1536-D 特征
```

它把 lib 里 `fit()` / `predict()` 共用的整条聚合管线一并固化进 ONNX：
`3x3 AvgPool → AdaptiveAvgPool(28) → cat → reshape`。C++ 侧拿到的直接是
memory bank 检索需要的行格式，无需再重写下游算子。代价是聚合逻辑被
(按当前输入尺寸 224x224) 固定，改输入分辨率需重新导出。

## 输入预处理（务必与 lib 一致）

lib 用的是 ImageNet 归一化 + Resize256/CenterCrop224。C++ 加载图片后：

```text
resize → 256x256 → center-crop 224x224 → 转 FP32
→ (x - mean) / std，mean=[0.485,0.456,0.406], std=[0.229,0.224,0.225]
→ 排列成 NCHW [1,3,224,224] 喂给 ONNX
```

## C++ / TRT 部署衔接

两个 ONNX 都是**固定 batch=1、固定 shape**，可直接被
`onnxruntime` / `TensorRT` / `onnx2trt` 解析，无需动态 shape。

### TensorRT 关键点

- **取中间层特征**：`export_features.onnx` 已经把 layer2/layer3 声明成
  输出张量。构建 TRT engine 时（trtexec 或 Python API）这两个就是合法输出，
  C++ 侧 `context.get_tensor_address("layer2"/"layer3")` 直接拿特征图。
  这回答"如何提取想要的特征层"：**把层 mark 成 ONNX/engine 输出即可**，
  之后再反查该层在 ONNX 里的节点名，导入时按名字取 binding。
- **固定 shape**：WideResNet50 全卷积，224 输入下 layer2/layer3 均为静态，
  构建 engine 用 fixed shape，省去动态优化量。
- **预处理可下移到 TRT**：若想省 CPU 开销，可在 ONNX 前部加 normalize 子图，
  但 lib 的预处理是 CPU 标准，通常保留在 C++ host 侧更简单。

### 检索（memory bank KNN）走 C++ 的考量

PatchCore 推理的耗时大头是**前向 CNN 出特征**，而不是 KNN 检索本身。单张图
784 个 patch 对 memory bank 的检索：

- **CPU faiss（IndexFlatL2）**：单图通常几毫秒级，绝大多数场景足够。
- **GPU faiss（GpuIndexFlatL2）**：收益主要在**高批量 / 超大 memory bank**
  （数十万+向量）时才明显；且要自己编译 libfaiss（FAISS_ENABLE_GPU=ON），
  并注意与 TRT 的 CUDA stream 隔离（别共享默认流）。
- **更轻的替代**：若 memory bank 固定且 < 数万行，直接用 BLAS/L2 暴力距离
  或写个 AVX 循环即可，省掉 faiss 依赖和 stream 冲突。

**建议先量化再决定**：固定输入跑一轮 CPU-vs-GPU faiss 延迟对比，用数据说话。

## 已用到的运行环境（仅导出用，部署不依赖 Python）

- 环境：`selfpatchcore` conda env（torch 2.13 + torchvision 0.28 + onnx 1.22 + onnxruntime 1.23）
- 这些只用于**导出**和**验证**；C++/TRT 部署侧不需要 Python。

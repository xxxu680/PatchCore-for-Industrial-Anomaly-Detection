"""
ONNX 特征提取导出脚本 —— 供 C++/TensorRT 部署使用。

背景（对应 lib/patch_core.py）：
  PatchCore 用 WideResNet50 做 backbone，取 layer2[-1] 和 layer3[-1] 的
  中间特征图，然后经过 3x3 AvgPool 邻域聚合 + AdaptiveAvgPool 对齐到 28x28
  + 通道拼接 + reshape 成 [B, 784, 1536] 的 patch 特征。

本脚本导出两个 ONNX 模型，覆盖两种部署取舍：

  1. export_features.onnx  （推荐 C++ 侧灵活性最高）
     输入:  [1, 3, 224, 224]  ImageNet 归一化图像
     输出:
        layer2: [1, 512, 28, 28]   layer2[-1] 原始特征图（高分辨率局部细节）
        layer3: [1, 1024, 14, 14]  layer3[-1] 原始特征图（低分辨率语义）
     用途: C++ 侧拿到原始特征图，自己算 avg/resize/cat/reshape，
           想要可视化热力图、或想换聚合方式都自由。

  2. export_patch.onnx
     输入:  [1, 3, 224, 224]
     输出:
        patch: [1, 784, 1536]   782 个 patch，每个 1536 维
     用途:  后端直接拿到 patch 特征喂给 faiss / 检索，无需再处理。
           但聚合逻辑被固化进 ONNX，想改就要重导。

用法:
  python export_features.py --outdir checkpoints
"""
import argparse
import torch
import torch.nn as nn
import torchvision


class BackboneFeatures(nn.Module):
    """复现 lib 的 hook 逻辑：手动 forward layer0..layer3，输出 f2/f3。"""

    def __init__(self):
        super().__init__()
        model = torchvision.models.wide_resnet50_2(weights="DEFAULT")
        model.eval()
        for p in model.parameters():
            p.requires_grad = False
        # WideResNet50 顶层顺序: conv1, bn1, relu, maxpool, layer1..4
        self.layer0 = nn.Sequential(
            model.conv1, model.bn1, model.relu, model.maxpool
        )
        self.layer1 = model.layer1
        self.layer2 = model.layer2
        self.layer3 = model.layer3

    def forward(self, x):
        x = self.layer0(x)
        x = self.layer1(x)
        x = self.layer2(x)
        f2 = x                        # [B, 512, 28, 28]
        x = self.layer3(x)
        f3 = x                        # [B, 1024, 14, 14]
        return f2, f3


class PatchFeatures(nn.Module):
    """复现 lib 里 fit/predict 共用的 patch 提取流程（严格一致）。"""

    def __init__(self, fmap_size=28):
        super().__init__()
        self.backbone = BackboneFeatures()
        self.avg = nn.AvgPool2d(3, stride=1)          # 3x3 局部邻域聚合
        self.resize = nn.AdaptiveAvgPool2d(fmap_size)  # 对齐到 28x28

    def forward(self, x):
        f2, f3 = self.backbone(x)          # [B,512,28,28], [B,1024,14,14]
        resized_maps = [self.resize(self.avg(fm)) for fm in (f2, f3)]
        patch_map = torch.cat(resized_maps, 1)        # [B,1536,28,28]
        B, C, H, W = patch_map.shape
        patch = patch_map.reshape(C, -1).T.view(B, H * W, C)  # [B,784,1536]
        return patch


def _check_export():
    """确认自适应池化后的空间尺寸是 28（决定 reshape 常数）。"""
    p = PatchFeatures()
    dummy = torch.randn(1, 3, 224, 224)
    with torch.no_grad():
        out = p(dummy)
    assert out.shape == (1, 784, 1536), f"patch 形状异常: {out.shape}"
    return out.shape


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--outdir", default="checkpoints")
    ap.add_argument("--dummy-seed", type=int, default=0)
    args = ap.parse_args()

    torch.manual_seed(args.dummy_seed)
    dummy = torch.randn(1, 3, 224, 224)

    # ---- 1) backbone 多输出特征图 ----
    bb = BackboneFeatures().eval()
    with torch.no_grad():
        bb(dummy)
    torch.onnx.export(
        bb,
        dummy,
        f"{args.outdir}/export_features.onnx",
        input_names=["input"],
        output_names=["layer2", "layer3"],
        opset_version=17,
        dynamic_axes=None,
    )
    print("[OK] export_features.onnx  (layer2: [1,512,28,28], layer3: [1,1024,14,14])")

    # ---- 2) 完整 patch 特征 ----
    p = PatchFeatures().eval()
    with torch.no_grad():
        p(dummy)
    torch.onnx.export(
        p,
        dummy,
        f"{args.outdir}/export_patch.onnx",
        input_names=["input"],
        output_names=["patch"],
        opset_version=17,
        dynamic_axes=None,
    )
    print(f"[OK] export_patch.onnx  (patch: {_check_export()})")


if __name__ == "__main__":
    main()

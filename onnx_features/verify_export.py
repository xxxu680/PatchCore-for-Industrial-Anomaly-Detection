"""
验证脚本 —— 检查导出的 ONNX 特征与 lib/patch_core.py 的逻辑一致。

对比对象：
  - export_features.onnx 的 layer2/layer3 输出  vs  lib 的 hook 截获特征
  - export_patch.onnx    的 patch 输出        vs  lib 的 patch 提取流程

用法:
  python verify_export.py --onnx_dir checkpoints --img_size 224
"""
import argparse
import sys
import os

import numpy as np
import onnxruntime as ort
import torch
import torch.nn.functional as F

# 让 lib 可导入
BASE = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, BASE)

from lib.patch_core import PatchCore  # noqa: E402


def run_ort(path, x_np):
    so = ort.SessionOptions()
    so.log_severity_level = 3
    sess = ort.InferenceSession(path, so, providers=["CPUExecutionProvider"])
    name_map = {
        out.name: None for out in sess.get_outputs()
    }
    feeds = {sess.get_inputs()[0].name: x_np}
    out = sess.run(None, feeds)
    return dict(zip(name_map.keys(), out))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--onnx_dir", default="checkpoints")
    ap.add_argument("--img_size", type=int, default=224)
    ap.add_argument("--tol", type=float, default=1e-4)
    args = ap.parse_args()

    torch.manual_seed(7)
    x = torch.randn(1, 3, args.img_size, args.img_size)
    x_np = x.numpy()

    # ===== ONNX 输出 =====
    f_onnx = run_ort(os.path.join(args.onnx_dir, "export_features.onnx"), x_np)
    p_onnx = run_ort(os.path.join(args.onnx_dir, "export_patch.onnx"), x_np)
    print("ONNX features 输出 shape:", {k: v.shape for k, v in f_onnx.items()})
    print("ONNX patch    输出 shape:", {k: v.shape for k, v in p_onnx.items()})

    # ===== lib 参考输出 =====
    pc = PatchCore(f_coreset=1.0)  # 跳过 coreset，只用特征提取
    feature_maps = pc(x)  # -> [layer2, layer3]
    lib_f2 = feature_maps[0].detach()  # [1,512,28,28]
    lib_f3 = feature_maps[1].detach()  # [1,1024,14,14]
    # 复现 lib 的 patch 提取（fit/predict 共用逻辑）
    pc.avg = torch.nn.AvgPool2d(3, stride=1)
    pc.resize = torch.nn.AdaptiveAvgPool2d(feature_maps[0].shape[-2])
    resized_maps = [pc.resize(pc.avg(fm)) for fm in feature_maps]
    patch_map = torch.cat(resized_maps, 1)          # [1,1536,28,28]
    lib_patch = patch_map.reshape(patch_map.shape[1], -1).T  # [784,1536]

    # 逐通道/逐层比较
    def cmp(name, a, b):
        a = np.asarray(a); b = np.asarray(b)
        assert a.shape == b.shape, f"{name} shape 不一致: {a.shape} vs {b.shape}"
        diff = np.abs(a - b)
        maxd = diff.max()
        ok = maxd < args.tol
        print(f"  [{'OK' if ok else 'FAIL'}] {name}: shape={a.shape} "
              f"max_abs_diff={maxd:.2e} metric={np.mean(a*b):.4f}")
        return ok

    print("\n=== 与 lib 参考逐项对比 ===")
    r1 = cmp("layer2   (onnx vs lib)",  f_onnx["layer2"],  lib_f2.numpy())
    r2 = cmp("layer3   (onnx vs lib)",  f_onnx["layer3"],  lib_f3.numpy())
    r3 = cmp("patch    (onnx vs lib)",  p_onnx["patch"][0], lib_patch.numpy())

    all_ok = r1 and r2 and r3
    print("\n结论:", "全部一致 ✅" if all_ok else "存在差异 ❌")
    return 0 if all_ok else 1


if __name__ == "__main__":
    sys.exit(main())

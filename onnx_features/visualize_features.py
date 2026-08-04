"""
逐通道热力图对比（PIL 版，不依赖 matplotlib/font）—— ONNX vs lib 特征图 3 格图。

对 layer2(512ch) / layer3(1024ch) 每个通道生成一张横向 3 格图：
   左格 ONNX 热力图  |  中格 lib 热力图  |  右格 abs(ONNX-lib) 差图

heatmap 算法统一：
  - 每格独立 min-max 归一化到 [0,1]
  - 用 inferno 标准 colormap LUT 插值映射成 RGB
  - diff 格子用自身尺度归一化（体现绝对差异结构）

之所以不用 matplotlib：该 conda 环境 (selfpatchcore) 里 matplotlib 的 font
缓存 Agg 后端会原生崩溃（SIGSEGV 无 traceback），PIL 更稳。

用法:
  python visualize_features.py --onnx_dir checkpoints --outdir heatmaps
可选:
  --layers layer2,layer3   指定层（默认 layer2,layer3）
  --max-ch 20              每层只画前 N 通道（0=全量）
  --w 224                  每格输出宽度像素（特征图按此放大）
"""
import argparse
import os
import sys
import time

import numpy as np
import onnxruntime as ort
import torch
from PIL import Image, ImageFont, ImageDraw

BASE = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, BASE)
from lib.patch_core import PatchCore  # noqa: E402


# ---------- inferno 标准 colormap LUT（256x3，uint8） ----------
_INFERNO = np.array([
    [0,0,4],[0,0,8],[0,1,12],[1,1,17],[2,2,22],[3,3,27],[4,4,32],
    [5,5,37],[6,7,43],[8,8,48],[10,10,54],[12,12,60],[14,14,65],
    [17,16,71],[20,18,76],[23,20,81],[26,22,86],[30,24,91],[34,26,96],
    [38,27,100],[42,29,104],[47,30,108],[52,31,112],[57,32,115],[62,34,118],
    [67,35,121],[73,36,123],[79,37,125],[85,39,126],[91,40,127],[97,42,128],
    [103,43,128],[110,45,128],[116,47,127],[123,48,126],[129,50,125],
    [136,52,123],[142,54,121],[149,56,118],[156,58,115],[162,60,112],
    [169,63,108],[176,65,104],[182,68,99],[189,70,95],[196,73,90],
    [202,76,85],[209,79,80],[215,82,75],[222,85,70],[228,89,65],
    [235,92,60],[241,96,55],[247,100,50],[252,105,46],[255,110,43],
    [255,116,40],[255,122,38],[255,128,36],[255,134,35],[255,140,34],
    [255,146,33],[255,152,32],[255,159,31],[255,165,30],[255,171,29],
    [255,178,28],[255,184,27],[255,190,26],[255,196,26],[255,203,25],
    [255,209,24],[255,215,23],[255,222,22],[255,228,22],[255,234,21],
    [255,240,20],[252,245,18],[246,250,18],[240,254,16],[236,255,13],
], dtype=np.float32)
# 平滑插值到 256 项 LUT
ix = np.linspace(0, 1, _INFERNO.shape[0])
_lut_r = np.interp(np.linspace(0, 1, 256), ix, _INFERNO[:, 0])
_lut_g = np.interp(np.linspace(0, 1, 256), ix, _INFERNO[:, 1])
_lut_b = np.interp(np.linspace(0, 1, 256), ix, _INFERNO[:, 2])


def heatmap_rgb(arr, w):
    """arr[H,W] -> RGB PIL Image(w, H/arr.shape[0]*w)，min-max 归一化 + inferno。"""
    arr = np.asarray(arr, dtype=np.float32)
    lo, hi = arr.min(), arr.max()
    if hi - lo < 1e-9:               # 常数通道避免除零
        norm = np.zeros_like(arr)
    else:
        norm = (arr - lo) / (hi - lo)
    idx = np.clip(norm * 255.0, 0, 255).astype(np.int32)
    rgb = np.stack([_lut_r[idx], _lut_g[idx], _lut_b[idx]], axis=-1)
    h, w0 = rgb.shape[:2]
    scale = w / float(w0)
    new_h = max(1, int(round(h * scale)))
    pil = Image.fromarray(rgb.astype(np.uint8), "RGB").resize((w, new_h))
    return pil


def make_input(seed=0, size=224):
    rng = np.random.RandomState(seed)
    img = rng.rand(1, 3, size, size).astype(np.float32)
    mean = np.array([0.485, 0.456, 0.406]).reshape(1, 3, 1, 1).astype(np.float32)
    std = np.array([0.229, 0.224, 0.225]).reshape(1, 3, 1, 1).astype(np.float32)
    return (img - mean) / std


def make_input_from_image(path, size=224, resize=256):
    """从图片文件加载，走与 lib MVTecTestDataset 完全一致的预处理：
    BICUBIC Resize(resize) → CenterCrop(size) → ImageNet 归一化。"""
    from PIL import Image
    im = Image.open(path).convert("RGB")
    # Resize 保持宽高比（BICUBIC）
    w, h = im.size
    if w >= h:
        nw, nh = resize, int(round(resize * h / w))
    else:
        nh, nw = resize, int(round(resize * w / h))
    im = im.resize((max(nw, 1), max(nh, 1)), Image.BICUBIC)
    # CenterCrop
    cw, ch = im.size
    left = (cw - size) // 2
    top = (ch - size) // 2
    im = im.crop((left, top, left + size, top + size))
    arr = np.asarray(im, dtype=np.float32) / 255.0          # [H,W,C] -> [0,1]
    arr = arr.transpose(2, 0, 1)[None, ...]                  # [1,3,224,224]
    mean = np.array([0.485, 0.456, 0.406]).reshape(1, 3, 1, 1).astype(np.float32)
    std = np.array([0.229, 0.224, 0.225]).reshape(1, 3, 1, 1).astype(np.float32)
    return (arr - mean) / std


def run_onnx(path, x_np):
    so = ort.SessionOptions()
    so.log_severity_level = 3
    sess = ort.InferenceSession(path, so, providers=["CPUExecutionProvider"])
    feeds = {sess.get_inputs()[0].name: x_np}
    return sess.run(None, feeds)


def run_lib(x):
    torch.manual_seed(0)
    pc = PatchCore(f_coreset=1.0)
    with torch.no_grad():
        fm = pc(torch.from_numpy(x))
    return fm[0].numpy(), fm[1].numpy()


def _try_font(size):
    for p in ["C:/Windows/Fonts/msyh.ttc", "C:/Windows/Fonts/arial.ttf",
              "C:/Windows/Fonts/segoeui.ttf"]:
        if os.path.exists(p):
            try:
                return ImageFont.truetype(p, size)
            except Exception:
                continue
    return ImageFont.load_default()


def make_three_panel(layer_name, ch, onnx_fm, lib_fm, out_path, w=224):
    """生成 1 张横向 3 格图：ONNX | lib | abs diff，写 out_path(无标签角标版本)。"""
    a = np.asarray(onnx_fm[ch], dtype=np.float32)
    b = np.asarray(lib_fm[ch], dtype=np.float32)
    diff = np.abs(a - b)

    pA = heatmap_rgb(a, w)
    pB = heatmap_rgb(b, w)
    pD = heatmap_rgb(diff, w)

    H = max(pA.height, pB.height, pD.height)
    gap = 6
    canvas = Image.new("RGB", (w * 3 + gap * 2 + 60, H + 40), (20, 20, 20))
    draw = ImageDraw.Draw(canvas)
    fnt = _try_font(16)
    # 左格：ONNX
    canvas.paste(pA, (10, 30))
    draw.text((10, 4), f"ONNX {layer_name} c{ch}", fill=(255, 220, 100), font=fnt)
    # 中格：lib
    canvas.paste(pB, (w + gap + 10, 30))
    draw.text((w + gap + 10, 4), f"lib  {layer_name} c{ch}", fill=(120, 255, 120), font=fnt)
    # 右格：abs diff
    canvas.paste(pD, (w * 2 + gap * 2 + 10, 30))
    draw.text((w * 2 + gap * 2 + 10, 4), f"abs diff  max={diff.max():.2e}",
              fill=(255, 120, 120), font=fnt)

    canvas.save(out_path)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--onnx_dir", default="checkpoints")
    ap.add_argument("--outdir", default="heatmaps")
    ap.add_argument("--layers", default="layer2,layer3")
    ap.add_argument("--max-ch", type=int, default=0)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--w", type=int, default=224)
    ap.add_argument("--image", default=None,
                    help="用真实图片文件（走 Resize256+CenterCrop224+ImageNet 归一化）替代随机图")
    args = ap.parse_args()

    if args.image:
        x_np = make_input_from_image(args.image)
        print(f"输入图：{args.image}  shape={x_np.shape}（Resize256+CenterCrop224+ImageNet归一化）")
    else:
        x_np = make_input(args.seed)
        print(f"输入图 seed={args.seed}  shape={x_np.shape}")

    print("~ 运行 ONNX (export_features.onnx) ...")
    f_onx = run_onnx(os.path.join(args.onnx_dir, "export_features.onnx"), x_np)

    print("~ 运行 lib (PatchCore hook) ...")
    f2_lib, f3_lib = run_lib(x_np)
    f2_onx, f3_onx = f_onx[0], f_onx[1]

    maps = {"layer2": (f2_onx[0], f2_lib[0]), "layer3": (f3_onx[0], f3_lib[0])}
    layers = [l.strip() for l in args.layers.split(",") if l.strip()]

    os.makedirs(args.outdir, exist_ok=True)
    ts = time.strftime("%H%M%S")
    total = 0
    for lname in layers:
        a, b = maps[lname]
        n_ch = a.shape[0]
        take = min(n_ch, args.max_ch) if args.max_ch > 0 else n_ch
        sub = os.path.join(args.outdir, lname)
        os.makedirs(sub, exist_ok=True)
        print(f"层 {lname}: 共 {n_ch} 通道，本次出图 {take} 张")
        for c in range(take):
            if (c + 1) % 50 == 0 or c == take - 1:
                print(f"    {lname} 通道 {c+1}/{take}", flush=True)
            out = os.path.join(sub, f"c{c:04d}_{ts}.png")
            make_three_panel(lname, c, a, b, out, w=args.w)
            total += 1

    print(f"\n完成：共生成 {total} 张 3 格图 → {os.path.abspath(args.outdir)}")


if __name__ == "__main__":
    main()

"""对真实图片做 ONNX vs lib 数值一致性抽查。"""
import os, sys
import numpy as np
import onnxruntime as ort
import torch

BASE = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, BASE)
from lib.patch_core import PatchCore  # noqa

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import visualize_features as V  # noqa


def run_onnx(path, x_np):
    so = ort.SessionOptions(); so.log_severity_level = 3
    s = ort.InferenceSession(path, so, providers=["CPUExecutionProvider"])
    return s.run(None, {s.get_inputs()[0].name: x_np})


img_path = os.path.join(os.path.dirname(os.path.abspath(__file__)), "testimg/1.jpg")
x_np = V.make_input_from_image(img_path)
print("input", x_np.shape)

f_onx = run_onnx("checkpoints/export_features.onnx", x_np)
torch.manual_seed(0)
pc = PatchCore(f_coreset=1.0)
with torch.no_grad():
    f_lib = pc(torch.from_numpy(x_np))

for name, o, l in [("layer2", f_onx[0], f_lib[0].numpy()),
                   ("layer3", f_onx[1], f_lib[1].numpy())]:
    d = np.abs(o - l)
    print(f"{name}: onx{o.shape} lib{l.shape} max_abs_diff={d.max():.2e} mean={d.mean():.2e}")

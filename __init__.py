# libv2 — PatchCore 升级版
# 改进点：
#   1. FAISS GPU 加速最近邻搜索（替代 torch.cdist）
#   2. 模型保存/加载（memory bank 持久化）
#   3. 改进的权重修正（去掉 sqrt(D) 温度参数，用 max-subtraction）
#   4. 多尺度特征融合（layer1+2+3）
#   5. 支持多 backbone 集成（Ensemble）

from .patch_core import PatchCoreV2
from .data import MVTecDataset, mvtec_classes, DEFAULT_SIZE
from .run import run_model

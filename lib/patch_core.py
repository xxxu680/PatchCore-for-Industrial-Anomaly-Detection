import torch
from torch import tensor
from torch.utils.data import DataLoader
from torch.nn import functional as F
import torchvision
import torchvision.transforms as T

from tqdm import tqdm
from PIL import Image
import numpy as np
from sklearn.metrics import roc_auc_score

from .utils import gaussian_blur, get_coreset_faiss

import os
import matplotlib.pyplot as plt
from PIL import Image
import torchvision.transforms.functional as TF
import cv2
import numpy as np
import os
from PIL import Image
import torch


class PatchCore(torch.nn.Module):
    """
    PatchCore: 工业异常检测 — 只用良品训练，检测并定位任意缺陷。
    
    核心思想（第1课）：
      将良品图片切成 patch → 提取特征 → 构建"记忆库"（memory bank）
      → 测试时每个 patch 跟记忆库中最像的 patch 比距离 → 距离大 = 缺陷
    
    论文：Roth et al., "Towards Total Recall in Industrial Anomaly Detection" (CVPR 2021)
    https://arxiv.org/abs/2106.08265
    
    流程概览（对应架构图）：
      训练（只用良品）：
        良品图 → [Backbone: WideResNet50] → layer2+3 特征 → patches → Memory Bank
                                                                          ↓
                                                                    Coreset 子采样 (1%-10%)
                                                                          ↓
                                                                  压缩后的 Memory Bank
      测试：
        测试图 → [同一 Backbone] → patches → 和 Memory Bank 比最近邻距离
                                                  ↓
                                        最大距离 → 图像级异常分数
                                        距离热力图 → 像素级定位图
    """

    def __init__(
            self,
            f_coreset: float = 0.01,  # Coreset 采样比例：保留百分之多少的 patches（0.01 = 1%）
            eps_coreset: float = 0.90,  # Sparse Random Projection 的 eps 参数（控制降维后的距离保真度）
            k_nearest: int = 3,  # K-NN 的 k 值：用多少最近邻来算权重修正
            vanilla: bool = True,  # True=原始PatchCore(WideResNet50), False=CLIP backbone
            backbone: str = 'wide_resnet50_2',
            image_size: int = 224
    ):
        """
        ─── 第2课：特征提取 — 为什么用 ImageNet 预训练模型？ ───
        
        问题：工业产品（瓶子、螺丝）和 ImageNet（猫、狗）完全不同，
             用 ImageNet 预训练的模型有用吗？
        
        答案：有用，而且很好用。CNN 前几层学的是通用视觉特征——
             边缘、纹理、角点、颜色渐变。—— 这些与具体任务无关。
             工业缺陷（划痕、凹坑、变色）本质上是局部纹理/形状的异常，
             ImageNet 预训练特征完全能 capture 这种差异。
        
        为什么取 layer2 + layer3，而不是 layer1 或 layer4？
          - layer1：太底层（边缘、blobs），区分力不够
          - layer2+3：中层特征（局部形状、纹理组合）—— 刚刚好
          - layer4：太顶层（面向"猫还是狗"分类），偏离工业检测
        
        实现方式：PyTorch hook —— 注册到 layer2[-1] 和 layer3[-1] 的最后一层，
                 每次 forward 自动截获这两个层的输出特征图。
        
        数据流（以 224x224 输入为例）：
          输入 [1, 3, 224, 224]
            → WideResNet50
              → layer2 output [1, 512, 28, 28]   ← hook 截获
              → layer3 output [1, 1024, 14, 14]  ← hook 截获
        """
        assert f_coreset > 0
        assert eps_coreset > 0
        assert k_nearest > 0
        assert image_size > 0

        super(PatchCore, self).__init__()

        # 先把参数存到 self 上，后面 hook 注册等逻辑会用到
        self.f_coreset = f_coreset
        self.eps_coreset = eps_coreset
        self.k_nearest = k_nearest
        self.vanilla = vanilla
        self.backbone = backbone
        self.image_size = image_size

        if vanilla:
            print(f"Vanilla Mode")
        else:
            print(f"CLIP Mode")
        print(f"Net Used: {backbone}")

        def hook(module, input, output) -> None:
            """Hook: forward 时自动截获该层的输出特征图，存入 self.features。"""
            self.features.append(output)

        '''
        --如何使用hook自动获取特征图：
        
        def hook(module, input, output) -> None:
            """Hook: forward 时自动截获该层的输出特征图，存入 self.features。"""
            self.features.append(output)
        然后在对应层注册一下hook:
        self.model.layer2[-1].register_forward_hook(hook)
        然后正常forword即可实现收集：
        self.features = []
        _ = self.model(sample)
        return self.features（此时已收集到）
        '''
        # Register hooks
        if self.vanilla:
            # 用 torchvision.models 代替 torch.hub（避免 GitHub 访问问题）
            self.model = torchvision.models.wide_resnet50_2(weights='DEFAULT')
            self.model.layer2[-1].register_forward_hook(hook)
            self.model.layer3[-1].register_forward_hook(hook)
        else:
            import clip
            self.model, _ = clip.load(self.backbone, device="cpu")
            self.model.visual.layer2[-1].register_forward_hook(hook)
            self.model.visual.layer3[-1].register_forward_hook(hook)

        # Disable gradient computation
        self.model.eval()
        for param in self.model.parameters():
            param.requires_grad = False

        # Parameters (moved above — now only non-parameter init)
        self.memory_bank = []
        '''
        Vanilla PatchCore vs CLIP PatchCore

        核心区别只有一个：Backbone（特征提取器）不同。 其他所有东西（patch
        提取、memory bank、coreset、最近邻搜索）全都一样。
        Vanilla PatchCore（原始版本） 
        python
        backbones字典: 'WideResNet50' → 'wide_resnet50_2'
        self.model = torch.hub.load('pytorch/vision:v0.13.0', 'wide_resnet50_2',
        pretrained=True)    
        - 用 ImageNet 上预训练的 WideResNet50
        - 这是论文原版方案
        - 归一化用 ImageNet 的 mean/std：(0.485, 0.456, 0.406) / (0.229, 0.224,
        0.225)
        - 输入尺寸：Resize 256 → CenterCrop 224
        CLIP PatchCore（实验版本）    
        python
        backbones字典: 'ResNet50' → 'RN50',  'ResNet50-16' → 'RN50x16' 等
        self.model, _ = clip.load(backbone, device="cpu")   
        - 用 CLIP 的 Image Encoder 替代 WideResNet50
        - CLIP (Contrastive Language-Image Pre-training) 是 OpenAI 的模型，在 4
        亿图文对 上训练过，学到的特征更通用、泛化性更好
        - 可选的 CLIP backbone：    
        | 名称                  | 参数量 | 输入尺寸 | scale_factor |
        |-----------------------|--------|----------|--------------|
        | RN50 (ResNet50)       | 38M    | 224      | 1            |
        | RN101 (ResNet101)     | 55M    | 224      | 1            |
        | RN50x4 (ResNet50×4)   | 86M    | 288      | 2            |
        | RN50x16 (ResNet50×16) | 166M   | 384      | 4            |    
        - 归一化用 CLIP 的 mean/std：(0.481, 0.457, 0.408) / (0.268, 0.261, 0.275)
        - 输入尺寸更大，需要 BICUBIC 插值（CLIP 训练时的规范）
        实验结论（论文里的）  
        | 情况                 | 哪个更好？                  |
        |----------------------|-----------------------------|
        | 训练数据充足         | Vanilla (WideResNet50) 更好 |
        | 训练数据少（小样本） | CLIP RN50x16 超越 Vanilla   |  
        原因：
        - WideResNet50 只在 ImageNet 1.2M 图片上训练 -> 特征偏向自然图像分类
        - CLIP 在 4 亿图文对上训练 -> 特征更通用、泛化更强
        - 当训练数据少时，WideResNet50 的特征不够区分细微差异，CLIP
        的更强特征就体现优势了
        简单类比    
        Vanilla = "在 ImageNet 上训练过的特征提取器"
        CLIP = "在 4 亿互联网图文上训练过的特征提取器"   
        两者干的活完全一样：把图片转成特征向量。
        CLIP 见过的数据更多样，所以泛化性更好。  
        代码里做了哪些调整来支持 CLIP？  
        除了换模型，还有：
        1. 数据预处理不同 — CLIP 需要不同的归一化参数和插值方式
        2. forward 入口不同 — self.model.visual(sample) 而不是
        self.model(sample)（CLIP 的 model 包含 text + visual 两个编码器，只取
        visual 部分）
        3. 输入尺寸更大 — RN50x16 需要 384×384 输入（scale_factor=4
        会减少每张图片迭代的 batch，实际通过 tot = len(dataloader) // scale
        控制循环次数）

        '''

    def forward(self, sample: tensor):
        """
            Initialize self.features and let the input sample passing
            throught the backbone net self.model.
            The registered hooks will extract the layer 2 and 3 feature maps.
            Return:
                self.feature filled with extracted feature maps
        """

        self.features = []
        if self.vanilla:
            _ = self.model(sample)
        else:
            _ = self.model.visual(sample)  # Clip

        return self.features

    def fit(self, train_dataloader: DataLoader, scale: int = 1) -> None:

        """
        ─── 第2课（续）：从特征图到 Patch 特征 ───
        
        输入：feature_maps = [layer2_output, layer3_output]
          layer2: [B, 512, 28, 28]   — 较高分辨率，更多局部细节
          layer3: [B, 1024, 14, 14]  — 较低分辨率，更多语义信息
        
        处理流程（每个特征图独立做，然后合并）：
        
        第1步：邻域聚合 (AvgPool2d 3×3)
          - 为什么？让每个 patch 看到周围 3×3 邻域的信息
          - 效果：对局部偏移更鲁棒，感受野更大
          - 论文原话："locally aware patch features" — 局部感知 patch 特征
          - 形状变化：如 [B, 512, 28, 28] → [B, 512, 28, 28]（空间尺寸不变，做了平滑）
        
        第2步：尺寸对齐 (AdaptiveAvgPool2d)
          - layer2 是 28×28，layer3 是 14×14
          - 必须把 layer3 上采样到 28×28 才能在通道维度拼接
          - 用 AdaptiveAvgPool 而不是插值，避免引入额外噪声
        
        第3步：通道拼接 (torch.cat)
          - 拼接后的每个"位置"有 512+1024=1536 维特征
          - 这 1536 维向量 = 一个 patch 的特征
        
        第4步：展平
          - 28×28=784 个 patch，每个 1536 维
          - 形状：[784, 1536]
        
        一张 224×224 图片 → 784 个 patch，每个 patch 对应原图 ~8×8 像素区
        （因为有 3×3 邻域聚合，实际感受野更大）
        """
        tot = len(train_dataloader) // scale
        '''
        --tot:用来减少数据减少计算
        scale 的作用：控制训练时每张图片只处理 1/scale 的 epoch。
        用 scale=4 就是每 4 张只取 1 张训练，减小 memory bank
         规模，同时论文实验显示小数据集上 RN50x16 用更少数据也能达到好效果。
         但这其实是个粗糙的做法
    
         它相当于 随机丢弃训练数据，并不是真正的 epoch 控制。更好的做法是设置
         DataLoader 的采样器或者限制迭代轮次。
         
         更干净的做法是用 SubsetRandomSampler，在 DataLoader 层面就控制取多少数据：
         python
         from torch.utils.data import SubsetRandomSampler
         比如 MVTec bottle 类有 209 张训练图，scale=4 只想要 52 张
         n_total = len(train_dataset)
         n_keep = n_total // scale
         随机选 52 张的索引
         indices = np.random.choice(n_total, n_keep, replace=False)
         sampler = SubsetRandomSampler(indices)
         DataLoader 只加载这 52 张
         train_loader = DataLoader(train_dataset, sampler=sampler)
         
         
        '''
        counter = 0

        for sample, _ in tqdm(train_dataloader, total=tot):
            feature_maps = self(sample)  # → [layer2 (B,512,28,28), layer3 (B,1024,14,14)]

            # 邻域聚合：3×3 平均池化
            # 让每个 patch 感知周围 3×3 邻域，提高鲁棒性
            self.avg = torch.nn.AvgPool2d(3, stride=1)
            fmap_size = feature_maps[0].shape[-2]  # 取 layer2 的空间尺寸: 28
            self.resize = torch.nn.AdaptiveAvgPool2d(fmap_size)

            # 第1步：avg(3×3) 局部邻域聚合
            # 第2步：adaptive pool 对齐到 layer2 的尺寸
            resized_maps = [self.resize(self.avg(fmap)) for fmap in feature_maps]
            # 第3步：通道拼接 [512+1024=1536, 28, 28]
            patch = torch.cat(resized_maps, 1)
            # 第4步：展平 → [784, 1536]
            patch = patch.reshape(patch.shape[1], -1).T
            '''
            patch.reshape(patch.shape[1], -1):[1, 1536, 28, 28] -> [1536, 28*28=784]
            为什么要转置？因为 memory bank 需要 N 行 × D 列 的格式：
            每行 = 一个 patch 的特征向量
            每列 = 特征维度
            '''

            self.memory_bank.append(patch)  # 追加到 memory bank 列表
            counter += 1
            if counter > tot:
                break
        # 合并所有patch的特征
        self.memory_bank = torch.cat(self.memory_bank, 0)  # VStack: [N_图片*784, 1536]

        # ─── 第3课：Coreset 子采样 ───
        # 现在 memory_bank 里有 N 张图片 × 784 个 patch，可能几十万行
        # Coreset 从这几十万中选最有代表性的 K 个 (K = f_coreset * N_total)
        # 详见 utils.py 中 get_coreset() 的实现
        if self.f_coreset < 1:
            coreset_idx = get_coreset_faiss(
                self.memory_bank,
                l=int(self.f_coreset * self.memory_bank.shape[0]),
            )
            self.memory_bank = self.memory_bank[coreset_idx]

    # def evaluate(self, test_dataloader: DataLoader):
    #     """
    #     ─── 第4课：评估 — 计算 AUROC ───
    #
    #     遍历所有测试图片（良品 + 缺陷），对每张调用 predict() 得到：
    #       - image_score: 图像级异常分数（标量，越大越可能是缺陷）
    #       - segm_map: 像素级异常热力图（越亮的位置越可能是缺陷）
    #
    #     然后用 sklearn 的 roc_auc_score 计算两个指标：
    #       - image-level AUROC: 图像级检测能力（这张图有没有缺陷？）
    #       - pixel-level AUROC:  像素级定位能力（缺陷到底在哪？）
    #
    #     AUROC = 1.0 完美，0.5 随机猜
    #     MVTec 上 PatchCore 可达 image AUROC ~98.4%, pixel AUROC ~97.8%
    #
    #     ─── 代码逐行拆解 ───
    #
    #     image_preds/image_labels: 图像级 预测分数/真实标签
    #       label: 0=良品, 1=缺陷（来自 MVTecTestDataset）
    #       score: predict() 返回的图像级异常分数（越大越可能是缺陷）
    #
    #     pixel_preds/pixel_labels: 像素级 预测分数/真实标签
    #       mask: [1, 224, 224] 二值图，0=正常像素, 1=缺陷区域
    #       segm_map: [1, 224, 224] 预测热力图
    #
    #     为什么用 extend 而不用 append？
    #       append → [[50176个值], [50176个值], ...]  嵌套列表
    #       extend → [px1, px2, ..., px50176, px1, ...] 扁平列表
    #       roc_auc_score 需要扁平列表：每个像素一个标签 vs 每个像素一个预测值
    #
    #     数据集举例（bottle 类：20良品 + 10缺陷）：
    #       image_labels = [0,0,...,0, 1,1,...,1]      20个0 + 10个1
    #       image_preds  = [0.05,0.12,...,0.92,0.87,...]
    #       缺陷图分数(0.87~0.95) >> 良品图分数(0.05~0.12) → AUROC ≈ 1.0
    #     """
    #     image_preds = []
    #     image_labels = []
    #     pixel_preds = []
    #     pixel_labels = []
    #
    #     for sample, mask, label in tqdm(test_dataloader):
    #         # test_dataloader 返回三个值（来自 MVTecTestDataset.__getitem__）：
    #         #   sample: [3, 224, 224] 归一化后的图片
    #         #   mask: [1, 224, 224] ground truth 缺陷分割图（0=正常, 1=缺陷）
    #         #   label: 标量 图像级标签（0=良品, 1=缺陷）
    #         image_labels.append(label)  # 收集图像级真实标签
    #         pixel_labels.extend(mask.flatten().numpy())  # 收集像素级真实标签（extend展平）
    #
    #         score, segm_map = self.predict(sample)  # → 图像级分数 + 像素级热力图
    #
    #         image_preds.append(score.numpy())  # 收集图像级预测分数
    #         pixel_preds.extend(segm_map.flatten().numpy())  # 收集像素级预测分数（extend展平）
    #
    #     image_labels = np.stack(image_labels)  # 列表→array [N_测试图]
    #     image_preds = np.stack(image_preds)  # 列表→array [N_测试图]
    #
    #     # 计算 AUROC：随机抽一个正样本（缺陷）分数 > 随机抽一个负样本（良品）分数的概率
    #     image_level_rocauc = roc_auc_score(image_labels, image_preds)
    #     pixel_level_rocauc = roc_auc_score(pixel_labels, pixel_preds)
    #
    #     return image_level_rocauc, pixel_level_rocauc

    import os
    import matplotlib.pyplot as plt
    from PIL import Image
    import torchvision.transforms.functional as TF

    def evaluate(self, test_dataloader: DataLoader, save_dir: str = None):
        """
        ─── 第4课：评估 — 计算 AUROC ───

        遍历所有测试图片（良品 + 缺陷），对每张调用 predict() 得到：
          - image_score: 图像级异常分数（标量，越大越可能是缺陷）
          - segm_map: 像素级异常热力图（越亮的位置越可能是缺陷）

        然后用 sklearn 的 roc_auc_score 计算两个指标：
          - image-level AUROC: 图像级检测能力（这张图有没有缺陷？）
          - pixel-level AUROC:  像素级定位能力（缺陷到底在哪？）

        AUROC = 1.0 完美，0.5 随机猜
        MVTec 上 PatchCore 可达 image AUROC ~98.4%, pixel AUROC ~97.8%

        ─── 代码逐行拆解 ───

        image_preds/image_labels: 图像级 预测分数/真实标签
          label: 0=良品, 1=缺陷（来自 MVTecTestDataset）
          score: predict() 返回的图像级异常分数（越大越可能是缺陷）

        pixel_preds/pixel_labels: 像素级 预测分数/真实标签
          mask: [1, 224, 224] 二值图，0=正常像素, 1=缺陷区域
          segm_map: [1, 224, 224] 预测热力图

        为什么用 extend 而不用 append？
          append → [[50176个值], [50176个值], ...]  嵌套列表
          extend → [px1, px2, ..., px50176, px1, ...] 扁平列表
          roc_auc_score 需要扁平列表：每个像素一个标签 vs 每个像素一个预测值

        数据集举例（bottle 类：20良品 + 10缺陷）：
          image_labels = [0,0,...,0, 1,1,...,1]      20个0 + 10个1
          image_preds  = [0.05,0.12,...,0.92,0.87,...]
          缺陷图分数(0.87~0.95) >> 良品图分数(0.05~0.12) → AUROC ≈ 1.0
        """
        image_preds = []
        image_labels = []
        pixel_preds = []
        pixel_labels = []

        # 如果指定了保存目录，创建它
        if save_dir is not None:
            os.makedirs(save_dir, exist_ok=True)
            os.makedirs(os.path.join(save_dir, 'heatmaps'), exist_ok=True)
            os.makedirs(os.path.join(save_dir, 'overlays'), exist_ok=True)

        for idx, (sample, mask, label) in enumerate(tqdm(test_dataloader)):
            # test_dataloader 返回三个值（来自 MVTecTestDataset.__getitem__）：
            #   sample: [3, 224, 224] 归一化后的图片
            #   mask: [1, 224, 224] ground truth 缺陷分割图（0=正常, 1=缺陷）
            #   label: 标量 图像级标签（0=良品, 1=缺陷）
            image_labels.append(label)  # 收集图像级真实标签
            pixel_labels.extend(mask.flatten().numpy())  # 收集像素级真实标签（extend展平）

            score, segm_map = self.predict(sample)  # → 图像级分数 + 像素级热力图

            image_preds.append(score.numpy())  # 收集图像级预测分数
            pixel_preds.extend(segm_map.flatten().numpy())  # 收集像素级预测分数（extend展平）

            # ===== 保存热力图 =====
            # ===== 保存热力图 =====
            if save_dir is not None:
                self._save_visualization(
                    sample=sample,
                    segm_map=segm_map,
                    mask=mask,
                    label=label,
                    score=score,
                    idx=idx,
                    save_dir=save_dir
                )

        image_labels = np.stack(image_labels)  # 列表→array [N_测试图]
        image_preds = np.stack(image_preds)  # 列表→array [N_测试图]

        # 计算 AUROC：随机抽一个正样本（缺陷）分数 > 随机抽一个负样本（良品）分数的概率
        image_level_rocauc = roc_auc_score(image_labels, image_preds)
        pixel_level_rocauc = roc_auc_score(pixel_labels, pixel_preds)

        return image_level_rocauc, pixel_level_rocauc

    import cv2
    import numpy as np
    import os
    from PIL import Image
    import torch

    def _save_visualization(self, sample, segm_map, mask, label, score, idx, save_dir):
        """
        保存单张图片的：原始图、热力图、叠加图、GT mask（OpenCV 版本）

        Args:
            sample: [3, 224, 224] 或 [1, 3, 224, 224] 归一化张量
            segm_map: [1, 224, 224] 预测热力图
            mask: [1, 224, 224] GT mask
            label: 0=良品, 1=缺陷
            score: 图像级异常分数
            idx: 图片序号
            save_dir: 保存根目录
        """
        # 确保 sample 是 [C, H, W] 格式
        if sample.dim() == 4:  # [B, C, H, W]
            sample = sample[0]  # 取第一张

        # 确保 segm_map 是 [H, W] 格式
        if segm_map.dim() == 3:  # [1, H, W]
            segm_map = segm_map[0]
        elif segm_map.dim() == 4:  # [B, 1, H, W]
            segm_map = segm_map[0, 0]

        # 确保 mask 是 [H, W] 格式
        if mask.dim() == 3:  # [1, H, W]
            mask_np = mask[0].cpu().numpy()
        elif mask.dim() == 4:  # [B, 1, H, W]
            mask_np = mask[0, 0].cpu().numpy()
        else:
            mask_np = mask.cpu().numpy()

        # 反归一化：从 ImageNet 归一化恢复到 [0,1] 范围
        mean = torch.tensor([0.485, 0.456, 0.406]).view(3, 1, 1)
        std = torch.tensor([0.229, 0.224, 0.225]).view(3, 1, 1)

        # 确保 sample 在 CPU 上
        sample_cpu = sample.cpu()
        sample_denorm = sample_cpu * std + mean
        sample_denorm = torch.clamp(sample_denorm, 0, 1)  # 裁剪到有效范围

        # 转为 numpy [H, W, C] → OpenCV 是 BGR 格式
        img_np = sample_denorm.permute(1, 2, 0).numpy()
        img_np = (img_np * 255).astype(np.uint8)  # 转为 0-255
        img_bgr = cv2.cvtColor(img_np, cv2.COLOR_RGB2BGR)  # RGB → BGR

        # segm_map 转 numpy，归一化到 0-255
        segm_np = segm_map.cpu().numpy()
        segm_np = (segm_np - segm_np.min()) / (segm_np.max() - segm_np.min() + 1e-8)  # 归一化到 0-1
        segm_uint8 = (segm_np * 255).astype(np.uint8)  # 转为 0-255

        # 创建热力图（OpenCV 的 colormap）
        heatmap = cv2.applyColorMap(segm_uint8, cv2.COLORMAP_JET)  # [H, W, 3] BGR

        # 类别标签
        cls_name = "defect" if label == 1 else "good"

        # ===== 保存原始图 =====
        cv2.imwrite(
            os.path.join(save_dir, 'heatmaps', f"{idx:04d}_original.jpg"),
            img_bgr
        )

        # ===== 保存热力图（纯热力图，带文字标注） =====
        # 在热力图左上角添加文字
        heatmap_with_text = heatmap.copy()
        cv2.putText(
            heatmap_with_text,
            f"{cls_name} | max: {segm_np.max():.4f}",
            (10, 30),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.6,
            (255, 255, 255),
            1,
            cv2.LINE_AA
        )
        cv2.imwrite(
            os.path.join(save_dir, 'heatmaps', f"{idx:04d}_heatmap.jpg"),
            heatmap_with_text
        )

        # ===== 保存叠加图（原图 + 半透明热力图） =====
        # 热力图叠加到原图（alpha blending）
        overlay = cv2.addWeighted(img_bgr, 0.6, heatmap, 0.4, 0)

        # 添加文字
        cv2.putText(
            overlay,
            f"{cls_name} | score: {score:.4f}",
            (10, 30),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.6,
            (255, 255, 255),
            1,
            cv2.LINE_AA
        )
        cv2.imwrite(
            os.path.join(save_dir, 'overlays', f"{idx:04d}_overlay.jpg"),
            overlay
        )

        # ===== 保存 GT mask（仅缺陷图有） =====
        if label == 1:
            mask_uint8 = (mask_np * 255).astype(np.uint8)
            cv2.imwrite(
                os.path.join(save_dir, 'heatmaps', f"{idx:04d}_gt_mask.jpg"),
                mask_uint8
            )

    def predict(self, sample: tensor):
        """
        ─── 第4课：异常检测 + 异常定位 ───
        
        输入：测试图片 sample [1, 3, 224, 224]
        输出：
          s: 图像级异常分数（标量，越大越可能是缺陷）
          segm_map: 像素级定位热力图 [1, 224, 224]
        
        流程：
        第1步：提取测试图的 patch 特征（跟训练时完全一样）
        第2步：每个 patch 和 memory bank 算最近邻距离 → dist_score [784]
        第3步：选"最异常的那个 patch" = 距离最大的 → s*（图像级分数）
        第4步：用 KNN 权重修正 s* → s（图像级最终分数，论文 Eq 7）
        第5步：把所有 patch 的距离还原回 28×28 网格 → 上采样到 224×224
               → 高斯平滑 → 定位热力图
        """
        # ===== 第1步：提取测试图 patch 特征（和 fit() 完全一致） =====
        feature_maps = self(sample)
        resized_maps = [self.resize(self.avg(fmap)) for fmap in feature_maps]
        patch = torch.cat(resized_maps, 1)
        patch = patch.reshape(patch.shape[1], -1).T  # → [784, 1536]

        # ===== 第2步：每个测试 patch 和 memory bank 算 L2 距离 =====
        # distances: [784, N_coreset]  每个测试 patch → 每个记忆 patch 的距离
        distances = torch.cdist(patch, self.memory_bank, p=2.0)
        '''
        torch.cdist(x1, x2, p=2.0)
        x1: [M, D]  M 个点，每个 D 维
        x2: [N, D]  N 个点，每个 D 维
        返回: [M, N]  x1 中每个点 到 x2 中每个点的 p-范
        
        所以得到一个num(test_patch)*num(memory_bank_patch)的矩阵
        '''

        # dist_score: [784]  每个测试 patch 的最近邻距离（越小越"正常"）
        # dist_score_idxs: [784]  对应的最近邻在 memory bank 中的索引
        dist_score, dist_score_idxs = torch.min(distances, dim=1)  # 选出每个patch的最近聚距离
        '''
        dist_score: [784]  784 个 patch 各自到记忆库最近邻的距离
        值越大 → 记忆库里没有相似的 → 越可能是缺陷
        比如 dist_score 长这样：
        [0.3, 0.5, 0.2, 2.8, 0.4, 0.1, ..., 0.3]
        '''

        # ===== 第3步：图像级异常分数 s* =====
        # "最异常的 patch" = 最近邻距离最大的那个 patch
        s_idx = torch.argmax(dist_score)  # 选出哪个 patch 最异常（位置索引）
        '''# 第3号 patch，距离 2.8，最大
        这 784 个 patch 在 28×28 网格中的位置是：

                列0    列1    列2    列3    ...  列27
        行0     p0     p1     p2     p3    ...   p27
        行1     p28    p29    p30    p31   ...   p55
        ...
        行27    p756   p757   p758   p759  ...   p783

        s_idx = 3 → 第0行第3列 → 图片的右上区域
        '''
        s_star = torch.max(dist_score)  # 最大距离 = 初始异常分数
        '''
        s_star = tensor(2.8)
        含义：最异常 patch 的距离分数 = 2.8
        这就是论文 Eq 6 中的 s*，初始异常分数
        '''
        m_test_star = torch.unsqueeze(patch[s_idx], dim=0)  # 最异常的那个 patch 特征
        '''
        patch[3]             # → [1536]   1D 向量（第3号 patch 的特征）
        torch.unsqueeze(patch[3], dim=0)  # → [1, 1536]   加一个 batch 维度
        '''
        m_star = self.memory_bank[dist_score_idxs[s_idx]].unsqueeze(0)  # 它在记忆库中的最近邻
        '''
        第1层：dist_score_idxs[s_idx]
        dist_score_idxs: [784]  每个测试 patch 的最近邻在记忆库中的索引
        s_idx = 3 （最异常的那个测试 patch）

        dist_score_idxs[3]  # → tensor(1427)
        含义：第3号测试 patch 在记忆库中的最近邻是第 1427 号记忆 patch
        第2层：memory_bank[1427]
        memory_bank: [K, 1536]
        memory_bank[1427]                      # → [1536]  1D 向量
        torch.unsqueeze(memory_bank[1427], 0)  # → [1, 1536]
        '''
        # ===== 第4步：权重修正（论文 Eq 7） =====
        # 为什么需要权重 w？
        #   如果最异常的 patch 本身就在一个稀疏区域（它的最近邻也很远），
        #   那这个距离可能只是"正常波动"，不是真正缺陷。
        #   w 通过看"最异常 patch 的最近邻周围是否密集"来降低误报。
        #
        # 具体做法：
        #   找 m_star（最异常 patch 的最近邻）在 memory bank 中的 k 个最近邻
        #   算它们到 m_test_star 的距离分布 → w 越小说明越密集（正常波动）
        knn_dists = torch.cdist(m_star, self.memory_bank, p=2.0)
        _, nn_idxs = knn_dists.topk(k=self.k_nearest, largest=False)

        # 取第2到第k个最近邻（排除第1个=m_star本身）
        m_star_neighbourhood = self.memory_bank[nn_idxs[0, 1:]]  # [k-1, 1536]
        w_denominator = torch.linalg.norm(m_test_star - m_star_neighbourhood, dim=1)
        #      shape: [k-1]   每个邻居到最异常测试 patch 的距离
        norm = torch.sqrt(torch.tensor(patch.shape[1]))
        '''
        patch.shape[1] = 1536（特征维度）
        norm = sqrt(1536) ≈ 39.2
        这是softmax的温度参数，把距离缩放到exp的安全输入范围
        因为1536维空间的L2距离期望值约Θ(sqrt(D))
        '''
        '''
        为什么需要 w？

        想象两个场景：

        场景 A（真正缺陷）：          场景 B（正常波动）：
        记忆库:  · · · · ·              · ·   · · ·
                 · · ◆ · ·              · · ◆   · ·
                 · · · · ·              · ·   · · ·
                 ↑ ◆ 周围密集           ↑ ◆ 周围稀疏

        场景 A：m_star 周围挤满了其他记忆 patch
           → 测试 patch ★ 离它们都很远 → 肯定是缺陷
           → w ≈ 1，保留分数

        场景 B：m_star 周围本来就没几个记忆 patch
        → 测试 patch ★ 离它们远可能只是"这个区域本来就稀疏"
        → w < 1，降低分数，防止误报
        '''
        # Eq 7: w = 1 - exp(s*/norm) / sum(exp(dist_to_neighbors/norm))
        # 邻居越远 → w_denominator 越大 → w 越接近 1（保留原分数）
        # 邻居越近 → w_denominator 越小 → w 越接近 0（降低分数，防止误报）
        w = 1 - (torch.exp(s_star / norm) / torch.sum(torch.exp(w_denominator / norm)))
        # w = 1 - torch.softmax(torch.tensor([s_star, w_denominator]) / norm, dim=0)[0]
        '''
        为什么除norm:
        公式里：

     $$\frac{s^}{\sqrt{D}} \quad\text{和}\quad \frac{\|m_{test}^ -
     n_j\|}{\sqrt{D}}$$

     不是"距离除以特征数量"，而是 softmax 的温度参数（temperature scaling）。
     问题出在哪

     看这段代码在算什么：

     python
     w = 1 - torch.softmax(torch.tensor([s_star, w_denominator]) / norm,
     dim=0)[0]
     \________  ________/
     \/
     [s_star, d1, d2, ..., d_(k-1)]
     最异常patch的距离  +  邻居们到它的距离

     它本质上是一个 softmax：
     1. 把 s_star（最异常 patch 的距离）和邻居们的距离放在一起
     2. 用 softmax 算 s_star 占的比例
     3. 这个比例越小 → 说明邻居们也离得远 → m_star 周围稀疏 → w 接近 1

     但问题是：这些距离值（如 2.8、3.0 等）经过 exp() 后会非常大，导致 softmax
     输出接近 one-hot（一个接近 1，其他接近 0）。$\sqrt{D}$
     的作用就是把距离缩小到 exp 的合理输入范围。
     为什么偏偏是 $\sqrt{D}$

     1536 维向量的 L2 距离期望值 ≈ $\Theta(\sqrt{D})$。直观理解：

     - 1 维：两点距离 ≈ 0.5（平均）
     - 2 维：两点距离 ≈ 0.7
     - 100 维：两点距离 ≈ 4
     - 1536 维：两点距离 ≈ 几十

     所以 $\sqrt{1536} \approx 39.2$ 大致是 1536
     维空间中两点距离的量级。除以它就把距离缩放到 ≈ 0~2 的范围，这正好是 exp
     工作良好的区间。
     换个角度——这其实写错了

     说句实话，这个实现是不严谨的。论文 Eq 7 用的是：

     $$w = 1 - \frac{\exp(s^)}{\sum_{n \in N_b(m^)}\exp(\|m_{test}^ - n\|)}$$

     没有除以 $\sqrt{D}$。那个 norm 是这个教学项目的作者自己加的，为了防止 exp
     溢出。但除以 $\sqrt{D}$
     会严重削弱权重的区分能力，我之前算的数值例子也验证了——w 基本都在 0.6~0.67
     之间浮动。

     更正确的做法应该是去掉 norm，或者用特征维度的对数而不是平方根：

     python
     更好的归一化（虽然是随手写的，但比 sqrt(D) 合理）
     用在 exp 前做一次 max-subtraction（softmax 的 numerical stability trick）
     max_val = torch.max(torch.cat([s_star.unsqueeze(0), w_denominator]))
     w = 1 - (torch.exp(s_star - max_val) / torch.sum(torch.exp(w_denominator -
     max_val)))
        '''
        s = w * s_star  # 最终图像级异常分数（标量）

        # ===== 第5步：像素级定位热力图 =====
        # 每个 patch 都有一个 dist_score（到最近邻的距离）
        # 这些距离按原始网格位置排列 → 上采样到原图大小 → 高斯平滑
        fmap_size = feature_maps[0].shape[-2:]  # (28, 28)  layer2的空间尺寸
        segm_map = dist_score.view(1, 1, *fmap_size)  # [784] → [1, 1, 28, 28]
        '''
        dist_score: [784]  每个patch的最近邻距离
        view(1, 1, 28, 28): 还原到28×28网格
        每个格子的值 = 该位置patch到记忆库最近邻的距离
        值越大 = 该区域越可能是缺陷
        '''
        segm_map = torch.nn.functional.interpolate(  # 上采样到 224×224
            segm_map,  # 输入: [1, 1, 28, 28]
            size=(self.image_size, self.image_size),  # 输出: [1, 1, 224, 224]
            mode='bilinear'  # 双线性插值，平滑过渡
        )
        '''
        interpolate: 28×28 → 224×224
        每个粗网格被放大到 8×8 像素块
        双线性插值让块与块之间平滑过渡，不会出现马赛克
        '''
        segm_map = gaussian_blur(segm_map)  # 高斯平滑（sigma=4）
        '''
        gaussian_blur: sigma=4 的大核模糊
        进一步平滑热力图，消除patch边界带来的块状效应
        输出: [1, 224, 224]  像素级异常定位图
        亮区=可能缺陷，暗区=正常
        '''

        return s, segm_map

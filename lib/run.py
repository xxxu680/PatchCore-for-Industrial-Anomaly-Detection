# ─── 第6课：入口函数 — 串联 PatchCore 全流程 ───
#
# run_model('WideResNet50') 一句话跑完所有 MVTec 类别：
#   对每个类别（bottle, cable, capsule, ...）：
#     1. MVTecDataset(cls) → 自动下载+加载数据
#     2. PatchCore(f_coreset, ...) → 构建模型
#     3. patch_core.fit(train_dl) → 训练（提取patch+coreset）
#     4. patch_core.evaluate(test_dl) → 测试+算AUROC
#     5. 打印每个类别和平均 AUROC

from .data import MVTecDataset, mvtec_classes, DEFAULT_SIZE
from .patch_core import PatchCore
from .utils import backbones, dataset_scale_factor

ALL_CLASSES = mvtec_classes()


def run_model(
        classes: list = ALL_CLASSES,
        backbone: str = 'WideResNet50'
) -> None:
    """
    ─── 第6课：入口函数 — 串联全流程 ───
    
    对指定的 MVTec 类别列表，逐个执行完整流程：
      数据加载 → 模型初始化 → 训练（提取patch+coreset） → 测试评估 → 打印AUROC
    
    参数：
      classes: MVTec 类别列表，默认全部 15 类
               ['bottle', 'cable', ..., 'zipper']
      backbone: 使用的特征提取器
                'WideResNet50'  — 原始 PatchCore（Vanilla）
                'ResNet50'      — CLIP RN50
                'ResNet50-4'    — CLIP RN50x4
                'ResNet50-16'   — CLIP RN50x16
                'ResNet101'     — CLIP RN101
    
    完整流程（一张图看懂整个项目）：
    
      对每个类别 cls:
        1. train_dl, test_dl = MVTecDataset(cls).get_dataloaders()
           → 检查 datasets/<cls>/ 存在否，不存在自动下载
           → 返回训练 DataLoader 和测试 DataLoader
        
        2. patch_core = PatchCore(f_coreset, vanilla, backbone, image_size)
           → 加载预训练 backbone
           → 注册 hook 到 layer2/layer3
           
        3. patch_core.fit(train_dl, scale)
           → 遍历所有训练图片：
             for sample in train_dl:
               feature_maps = self(sample)      # 通过hook拿layer2+3特征图
               patch = 邻域聚合+拼接+展平       # [784, 1536]
               memory_bank.append(patch)
           → torch.cat(memory_bank)             # [N_图片*784, 1536]
           → get_coreset(memory_bank, ...)      # 贪心子采样，保留 f_coreset%
           
        4. patch_core.evaluate(test_dl)
           → 遍历所有测试图片：
             score, segm_map = self.predict(sample)
             → extract patch features           # 同fit
             → torch.cdist(patch, memory_bank)  # 算最近邻距离
             → s_star = max(dist_score)         # 最异常patch距离
             → w = 权重修正                     # 密度感知
             → s = w * s_star                   # 最终图像级分数
             → segm_map = 上采样+高斯平滑       # 像素级定位图
           → roc_auc_score(image_labels, image_preds)  # 图像级 AUROC
           → roc_auc_score(pixel_labels, pixel_preds)  # 像素级 AUROC
    
        5. 打印结果
    """

    f_coreset = 0.1  # Coreset 采样比例：保留 10% 的 patches

    # Vanilla or Clip version
    vanilla = backbone == "WideResNet50"

    results = {}    # key = class, Value = [image-level ROC AUC, pixel-level ROC AUC]
    
    # 根据 backbone 选择输入尺寸
    # CLIP 模型越大，需要的输入尺寸越大（RN50x16 需 384x384）
    if vanilla:
        size = DEFAULT_SIZE  # 224
    elif backbone == 'ResNet50':    # RN50
        size = 224
    elif backbone == 'ResNet50-4':  # RN50x4
        size = 288
    elif backbone == 'ResNet50-16': # RN50x16
        size = 384
    elif backbone == 'ResNet101':   # RN101
        size = 224
    else:
        raise Exception('You can use the following nets: ResNet50, ResNet50-4, ResNet50-16, ResNet50-64, ResNet101')

    print(f'Running PatchCore...')
    for cls in classes:
        # 第1步：加载数据
        train_dl, test_dl = MVTecDataset(cls, size=size, vanilla=vanilla).get_dataloaders()
        
        # 第2步：初始化模型（加载预训练backbone + 注册hook）
        patch_core = PatchCore(f_coreset, vanilla=vanilla, backbone=backbones[backbone], image_size=size)

        print(f'\nClass {cls}:')
        
        # 第3步：训练 — 提取patch特征 + 构建memory bank + coreset子采样
        print(f'Training...')
        patch_core.fit(train_dl, scale=dataset_scale_factor[backbone])

        # 第4步：测试 — 异常检测+定位 → 算AUROC
        print(f'Testing...')
        image_rocauc, pixel_rocauc = patch_core.evaluate(test_dl, './results/bottle')

        # 第5步：打印结果
        print(f'Results:')
        results[cls] = [float(image_rocauc), float(pixel_rocauc)]
        print(f'- Image-level ROC AUC = {image_rocauc:.3f}')
        # 注意原文有typo: Iixel-level → Pixel-level
        print(f'- Pixel-level ROC AUC = {pixel_rocauc:.3f}\n')

    # 计算全部类别的平均 AUROC
    image_results = [v[0] for k, v in results.items()]
    average_image_rocauc = sum(image_results) / len(image_results)
    pixel_results = [v[1] for k, v in results.items()]
    average_pixel_rocauc = sum(pixel_results) / len(pixel_results)

    print(f'- Average image-level ROC AUC = {average_image_rocauc:.3f}\n')
    print(f'- Average pixel-level ROC AUC = {average_pixel_rocauc:.3f}\n')



if __name__ == "__main__":
    run_model(classes=["bottle"],backbone='WideResNet50')

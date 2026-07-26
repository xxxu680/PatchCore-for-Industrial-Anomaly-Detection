# run.py
# ─── PatchCore V2 — 入口函数 ───

import sys
import os
import torch

# 设置缓存目录
os.environ['TORCH_HOME'] = './torch_cache'
os.environ['PYTORCH_HUB_CACHE'] = './torch_cache'

# 添加项目根目录到路径
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

# 现在可以使用绝对导入
from libv2.data import MVTecDataset, mvtec_classes, DEFAULT_SIZE
from libv2.patch_core import PatchCoreV2
from libv2.utils import backbones, dataset_scale_factor

ALL_CLASSES = mvtec_classes()


def run_model(
        classes: list = ALL_CLASSES,
        backbone: str = 'WideResNet50',
        use_faiss: bool = True,
        faiss_on_gpu: bool = False,
        faiss_index_type: str = 'auto',
        faiss_batch_size: int = 10000,
        multi_scale: bool = False,
        f_coreset: float = 0.01,
        coreset_method: str = 'kmeans',  # 'farthest', 'kmeans', 'random'
        save_dir: str = "./saved_models_v2",
        load_dir: str = None,
        use_local_model: bool = True,
) -> None:
    """
    PatchCore V2 入口函数（FAISS 完全加速版）

    参数:
      classes: MVTec 类别列表，默认全部 15 类
      backbone: backbone 名称
      use_faiss: 是否使用 FAISS 加速最近邻搜索
      faiss_on_gpu: FAISS 是否使用 GPU
      faiss_index_type: FAISS 索引类型 ('auto', 'flat', 'ivf', 'hnsw')
      faiss_batch_size: FAISS 批处理大小
      multi_scale: 是否启用多尺度特征融合
      f_coreset: Coreset 采样比例
      coreset_method: Coreset 采样方法 ('farthest', 'kmeans', 'random')
      save_dir: 模型保存目录
      load_dir: 如果指定，直接加载已保存的模型（不训练）
      use_local_model: 使用本地 torchvision 模型
    """
    vanilla = backbone == "WideResNet50"

    # 输入尺寸
    if vanilla:
        size = DEFAULT_SIZE
    elif backbone == 'ResNet50':
        size = 224
    elif backbone == 'ResNet50-4':
        size = 288
    elif backbone == 'ResNet50-16':
        size = 384
    elif backbone == 'ResNet101':
        size = 224
    else:
        raise Exception(f'Unknown backbone: {backbone}')

    results = {}

    for cls in classes:
        model_save_dir = f"{save_dir}/{backbone}/{cls}" if save_dir else None

        # 检查是否已有保存的模型
        if load_dir is not None:
            load_path = f"{load_dir}/{backbone}/{cls}"
            patch_core = PatchCoreV2(
                vanilla=vanilla,
                backbone=backbones[backbone],
                image_size=size,
                use_faiss=use_faiss,
                faiss_on_gpu=faiss_on_gpu,
                faiss_index_type=faiss_index_type,
                faiss_batch_size=faiss_batch_size,
                use_local_model=use_local_model,
                coreset_method=coreset_method,
            )
            print(f"\n[V2] Loading saved model for {cls}...")
            patch_core.load(load_path)
            train_dl, test_dl = MVTecDataset(cls, size=size, vanilla=vanilla).get_dataloaders()
        else:
            print(f"\n=== V2: {cls} ===")
            train_dl, test_dl = MVTecDataset(cls, size=size, vanilla=vanilla).get_dataloaders()

            patch_core = PatchCoreV2(
                f_coreset=f_coreset,
                vanilla=vanilla,
                backbone=backbones[backbone],
                image_size=size,
                use_faiss=use_faiss,
                faiss_on_gpu=faiss_on_gpu,
                faiss_index_type=faiss_index_type,
                faiss_batch_size=faiss_batch_size,
                multi_scale=multi_scale,
                save_dir=model_save_dir,
                use_local_model=use_local_model,
                coreset_method=coreset_method,
            )

            print(f"Training...")
            patch_core.fit(train_dl, scale=dataset_scale_factor[backbone])

        print(f"Testing...")
        image_auroc, pixel_auroc = patch_core.evaluate(test_dl, batch_predict=False)

        results[cls] = [float(image_auroc), float(pixel_auroc)]
        print(f"  Image AUROC: {image_auroc:.4f}  |  Pixel AUROC: {pixel_auroc:.4f}")

    # 平均结果
    image_results = [v[0] for v in results.values()]
    pixel_results = [v[1] for v in results.values()]
    print(f"\n{'=' * 50}")
    print(f"  Average Image AUROC: {sum(image_results) / len(image_results):.4f}")
    print(f"  Average Pixel AUROC: {sum(pixel_results) / len(pixel_results):.4f}")
    print(f"{'=' * 50}")

    return results


def run_inference(
        cls: str,
        model_dir: str,
        backbone: str = 'WideResNet50',
        use_faiss: bool = True,
        faiss_on_gpu: bool = False,
        coreset_method: str = 'kmeans',
):
    """
    直接加载已保存的模型做推理（不训练）。

    用法：
      run_inference('bottle', './saved_models_v2')
    """
    vanilla = backbone == "WideResNet50"
    if vanilla:
        size = DEFAULT_SIZE
    elif '16' in backbone:
        size = 384
    elif '4' in backbone:
        size = 288
    else:
        size = 224

    load_path = f"{model_dir}/{backbone}/{cls}"

    patch_core = PatchCoreV2(
        vanilla=vanilla,
        backbone=backbones[backbone],
        image_size=size,
        use_faiss=use_faiss,
        faiss_on_gpu=faiss_on_gpu,
        coreset_method=coreset_method,
    )
    patch_core.load(load_path)

    _, test_dl = MVTecDataset(cls, size=size, vanilla=vanilla).get_dataloaders()
    image_auroc, pixel_auroc = patch_core.evaluate(test_dl)

    print(f"\n{cls}: Image AUROC={image_auroc:.4f}, Pixel AUROC={pixel_auroc:.4f}")
    return image_auroc, pixel_auroc


if __name__ == "__main__":
    # 使用 K-Means 快速采样（推荐，稳定且快速）
    run_model(
        backbone='WideResNet50',
        use_faiss=True,
        faiss_on_gpu=True,  # CPU 模式更稳定
        f_coreset=0.01,
        coreset_method='farthest',  # 使用 K-Means 加速
        use_local_model=True,
    )

    # 如果需要使用最远点采样（精度更高但可能较慢）
    # run_model(
    #     backbone='WideResNet50',
    #     use_faiss=True,
    #     faiss_on_gpu=False,
    #     f_coreset=0.01,
    #     coreset_method='farthest',  # 使用最远点采样
    #     use_local_model=True,
    # )

    # 如果 K-Means 不可用，使用随机采样（最快）
    # run_model(
    #     backbone='WideResNet50',
    #     use_faiss=True,
    #     f_coreset=0.01,
    #     coreset_method='random',
    #     use_local_model=True,
    # )
# benchmark_faiss.py
import time
import torch
import numpy as np
from patch_core import PatchCoreV2
from data import MVTecDataset


def benchmark_faiss_performance(cls='bottle', backbone='WideResNet50'):
    """对比 FAISS 不同配置的性能"""

    vanilla = backbone == "WideResNet50"
    size = 224 if vanilla else 288

    results = {}

    configs = [
        {'name': 'No FAISS', 'use_faiss': False, 'faiss_on_gpu': False},
        {'name': 'FAISS CPU', 'use_faiss': True, 'faiss_on_gpu': False, 'index_type': 'flat'},
        {'name': 'FAISS CPU IVF', 'use_faiss': True, 'faiss_on_gpu': False, 'index_type': 'ivf'},
        {'name': 'FAISS GPU', 'use_faiss': True, 'faiss_on_gpu': True, 'index_type': 'flat'},
        {'name': 'FAISS GPU IVF', 'use_faiss': True, 'faiss_on_gpu': True, 'index_type': 'ivf'},
    ]

    train_dl, test_dl = MVTecDataset(cls, size=size, vanilla=vanilla).get_dataloaders()

    for config in configs:
        print(f"\n{'=' * 50}")
        print(f"Testing: {config['name']}")

        # 训练
        patch_core = PatchCoreV2(
            f_coreset=0.01,
            vanilla=vanilla,
            backbone=backbone,
            image_size=size,
            use_faiss=config['use_faiss'],
            faiss_on_gpu=config.get('faiss_on_gpu', False),
            faiss_index_type=config.get('index_type', 'flat'),
        )

        # 计时训练
        start_time = time.time()
        patch_core.fit(train_dl)
        train_time = time.time() - start_time

        # 计时测试
        start_time = time.time()
        image_auroc, pixel_auroc = patch_core.evaluate(test_dl)
        test_time = time.time() - start_time

        results[config['name']] = {
            'train_time': train_time,
            'test_time': test_time,
            'image_auroc': image_auroc,
            'pixel_auroc': pixel_auroc,
            'memory_bank_size': patch_core.memory_bank.shape[0],
        }

        print(f"  Train time: {train_time:.2f}s")
        print(f"  Test time: {test_time:.2f}s")
        print(f"  Image AUROC: {image_auroc:.4f}")
        print(f"  Pixel AUROC: {pixel_auroc:.4f}")

    # 打印对比结果
    print(f"\n{'=' * 50}")
    print("Performance Comparison:")
    print(f"{'Config':<20} {'Train(s)':<10} {'Test(s)':<10} {'Img AUROC':<10}")
    print("-" * 50)
    for name, metrics in results.items():
        print(
            f"{name:<20} {metrics['train_time']:<10.2f} {metrics['test_time']:<10.2f} {metrics['image_auroc']:<10.4f}")

    return results


if __name__ == "__main__":
    benchmark_faiss_performance()
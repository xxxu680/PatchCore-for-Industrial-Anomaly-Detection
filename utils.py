# utils.py - 优化内存版本
import torch
from torch import tensor
import numpy as np
from sklearn import random_projection
from PIL import ImageFilter
from torchvision import transforms
from tqdm import tqdm
import time
import gc

try:
    import faiss

    HAS_FAISS = True
except ImportError:
    HAS_FAISS = False
    print("[WARN] faiss not installed. Install: pip install faiss-cpu or faiss-gpu")


def get_coreset_fast(
        memory_bank: tensor,
        l: int = 1000,
        method: str = 'random',  # 'random' 是默认，最稳定
) -> tensor:
    """
    快速的 Coreset 近似方法（内存优化版）。

    方法:
        - 'random': 随机采样（最快，内存占用最小）
        - 'kmeans': K-Means 聚类采样（需要 sklearn，内存占用大）
        - 'farthest': 最远点采样（使用 FAISS）
    """
    n_samples = memory_bank.shape[0]
    device = memory_bank.device

    if l >= n_samples:
        return torch.arange(n_samples, device=device)

    if method == 'random':
        print(f"[Random] Sampling {l} points randomly from {n_samples}")
        indices = torch.randperm(n_samples, device=device)[:l]
        return indices

    elif method == 'kmeans':
        try:
            from sklearn.cluster import MiniBatchKMeans
            import numpy as np

            print(f"[KMeans] Sampling {l} centers from {n_samples} points...")
            print(f"[KMeans] Feature dimension: {memory_bank.shape[1]}")
            start_time = time.time()

            # 先随机下采样到合适的大小，减少内存使用
            max_samples_for_kmeans = 50000  # 限制样本数
            if n_samples > max_samples_for_kmeans:
                print(f"[KMeans] Downsampling from {n_samples} to {max_samples_for_kmeans} for clustering...")
                sample_indices = torch.randperm(n_samples, device=device)[:max_samples_for_kmeans]
                data_for_kmeans = memory_bank[sample_indices].cpu().numpy()
            else:
                data_for_kmeans = memory_bank.cpu().numpy()

            # 限制聚类数量
            n_clusters = min(l, 5000)  # 限制最大聚类数
            print(f"[KMeans] Using {n_clusters} clusters")

            # 使用更小的 batch_size
            batch_size = min(1000, len(data_for_kmeans) // 10)
            kmeans = MiniBatchKMeans(
                n_clusters=n_clusters,
                batch_size=batch_size,
                random_state=42,
                n_init=3,
                max_iter=50,  # 减少迭代次数
                verbose=0,
            )

            print(f"[KMeans] Fitting KMeans...")
            kmeans.fit(data_for_kmeans)

            # 找到每个聚类中心最近的样本（在原始数据中）
            print(f"[KMeans] Finding nearest samples...")
            centers = torch.tensor(kmeans.cluster_centers_, device=device)

            # 分批计算距离以避免内存溢出
            batch_size_dist = 5000
            all_indices = []

            for i in range(0, len(centers), batch_size_dist):
                batch_centers = centers[i:i + batch_size_dist]
                # 只计算部分样本的距离（加速）
                if n_samples > 100000:
                    # 随机选择一部分样本进行匹配
                    search_indices = torch.randperm(n_samples, device=device)[:50000]
                    search_bank = memory_bank[search_indices]
                    distances = torch.cdist(batch_centers, search_bank, p=2.0)
                    best_in_batch = torch.argmin(distances, dim=1)
                    all_indices.append(search_indices[best_in_batch])
                else:
                    distances = torch.cdist(batch_centers, memory_bank, p=2.0)
                    best_in_batch = torch.argmin(distances, dim=1)
                    all_indices.append(best_in_batch)

                # 清理内存
                del distances
                if torch.cuda.is_available():
                    torch.cuda.empty_cache()
                gc.collect()

            indices = torch.cat(all_indices)

            # 如果采样数量不够，补充随机采样
            if len(indices) < l:
                remaining = l - len(indices)
                random_indices = torch.randperm(n_samples, device=device)[:remaining]
                indices = torch.cat([indices, random_indices])[:l]

            elapsed = time.time() - start_time
            print(f"[KMeans] Completed in {elapsed:.2f}s")

            return indices[:l]

        except ImportError:
            print("[WARN] sklearn not installed, using random sampling")
            return torch.randperm(n_samples, device=device)[:l]
        except Exception as e:
            print(f"[WARN] KMeans failed: {e}, using random sampling")
            return torch.randperm(n_samples, device=device)[:l]

    elif method == 'farthest':
        return get_coreset_v2(
            memory_bank,
            l=l,
            eps=1.0,
            use_faiss=HAS_FAISS,
            faiss_on_gpu=False,
        )
    else:
        raise ValueError(f"Unknown method: {method}")


def get_coreset_v2(
        memory_bank: tensor,
        l: int = 1000,
        eps: float = 0.90,
        use_faiss: bool = True,
        faiss_on_gpu: bool = False,
) -> tensor:
    """
    改进的 Coreset 子采样 - FAISS 加速版（内存优化）
    """
    if not use_faiss or not HAS_FAISS:
        print("[INFO] Using PyTorch for coreset (FAISS disabled/unavailable)")
        return _get_coreset_torch(memory_bank, l, eps)

    device = memory_bank.device
    n_samples = memory_bank.shape[0]

    if l >= n_samples:
        return torch.arange(n_samples, device=device)

    print(f"[FAISS] Coreset sampling: {n_samples} -> {l} points")
    start_time = time.time()

    # JL 降维（如果 eps < 1）
    if eps < 1.0:
        try:
            transformer = random_projection.SparseRandomProjection(eps=eps)
            memory_bank_proj = torch.tensor(
                transformer.fit_transform(memory_bank.cpu().numpy()),
                dtype=memory_bank.dtype,
                device=device,
            )
        except ValueError:
            print("[WARN] SparseRandomProjection failed, using original features.")
            memory_bank_proj = memory_bank
    else:
        memory_bank_proj = memory_bank

    # 转换为 numpy (FAISS 需要)
    points_np = memory_bank_proj.cpu().numpy().astype(np.float32)
    d = points_np.shape[1]

    # 随机选择第一个点
    idx = np.random.randint(n_samples)
    coreset_idx = [idx]

    # 初始化 FAISS 索引
    try:
        if faiss_on_gpu and faiss.get_num_gpus() > 0:
            res = faiss.StandardGpuResources()
            # 限制 GPU 内存使用
            res.setTempMemory(256 * 1024 * 1024)  # 256MB
            config = faiss.GpuIndexFlatConfig()
            config.useFloat16 = True
            index = faiss.GpuIndexFlatL2(res, d, config)
            print("[FAISS] Using GPU for coreset sampling")
        else:
            index = faiss.IndexFlatL2(d)
            print("[FAISS] Using CPU for coreset sampling")
    except Exception as e:
        print(f"[WARN] FAISS index creation failed: {e}, falling back to CPU")
        index = faiss.IndexFlatL2(d)

    # 添加所有点到索引
    index.add(points_np)

    # 初始化距离数组
    min_distances = np.full(n_samples, np.inf, dtype=np.float32)

    # 计算第一个点的距离
    query = points_np[idx:idx + 1]
    distances, _ = index.search(query, 1)
    distances = distances.flatten()
    min_distances = distances.copy()
    min_distances[idx] = -1.0

    # 贪心选点
    pbar = tqdm(range(l - 1), desc="[FAISS] Coreset sampling")
    for step in pbar:
        idx = np.argmax(min_distances)
        coreset_idx.append(idx)

        query = points_np[idx:idx + 1]
        distances, _ = index.search(query, 1)
        distances = distances.flatten()

        min_distances = np.minimum(min_distances, distances)
        min_distances[idx] = -1.0

        if step % 100 == 0 or step == l - 2:
            pbar.set_postfix({'selected': len(coreset_idx)})

    elapsed = time.time() - start_time
    print(f"[FAISS] Coreset sampling completed in {elapsed:.2f}s")

    return torch.tensor(coreset_idx, device=device)


def _get_coreset_torch(
        memory_bank: tensor,
        l: int = 1000,
        eps: float = 0.90,
) -> tensor:
    """原始 PyTorch 版本的 Coreset（备用）"""
    print("[Torch] Using PyTorch for coreset sampling")
    coreset_idx = []
    n_samples = memory_bank.shape[0]

    if l >= n_samples:
        return torch.arange(n_samples, device=memory_bank.device)

    idx = np.random.randint(n_samples)
    coreset_idx.append(torch.tensor(idx))

    # 降维
    if eps < 1.0:
        try:
            transformer = random_projection.SparseRandomProjection(eps=eps)
            memory_bank_proj = torch.tensor(
                transformer.fit_transform(memory_bank),
                dtype=memory_bank.dtype,
            )
        except ValueError:
            memory_bank_proj = memory_bank
    else:
        memory_bank_proj = memory_bank

    if torch.cuda.is_available():
        memory_bank_proj = memory_bank_proj.cuda()

    last_item = memory_bank_proj[idx: idx + 1]
    min_distances = torch.linalg.norm(memory_bank_proj - last_item, dim=1)

    pbar = tqdm(range(l - 1), desc="[Torch] Coreset sampling")
    for step in pbar:
        distances = torch.linalg.norm(memory_bank_proj - last_item, dim=1)
        min_distances = torch.minimum(distances, min_distances)
        idx = torch.argmax(min_distances)
        last_item = memory_bank_proj[idx: idx + 1]
        min_distances[idx] = -1
        coreset_idx.append(idx.to("cpu"))

        if step % 100 == 0 or step == l - 2:
            pbar.set_postfix({'selected': len(coreset_idx)})

    return torch.stack(coreset_idx)


def gaussian_blur_v2(img: tensor) -> tensor:
    """高斯模糊（sigma=4）"""
    blur_kernel = ImageFilter.GaussianBlur(radius=4)
    tensor_to_pil = transforms.ToPILImage()
    pil_to_tensor = transforms.ToTensor()

    max_value = img.max()
    blurred_pil = tensor_to_pil(img[0] / max_value).filter(blur_kernel)
    blurred_map = pil_to_tensor(blurred_pil) * max_value

    return blurred_map


# backbone 映射表
backbones = {
    'WideResNet50': 'wide_resnet50_2',
    'ResNet101': 'RN101',
    'ResNet50': 'RN50',
    'ResNet50-4': 'RN50x4',
    'ResNet50-16': 'RN50x16',
}

dataset_scale_factor = {
    'WideResNet50': 1,
    'ResNet101': 1,
    'ResNet50': 1,
    'ResNet50-4': 2,
    'ResNet50-16': 4,
}
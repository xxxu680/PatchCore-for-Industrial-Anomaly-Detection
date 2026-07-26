# patch_core.py
import torch
from torch import tensor
from torch.utils.data import DataLoader
from torch.nn import functional as F
import torchvision
import numpy as np
from sklearn.metrics import roc_auc_score
from tqdm import tqdm
import os
import pickle
import time

from .utils import get_coreset_v2, get_coreset_fast, gaussian_blur_v2

try:
    import faiss

    HAS_FAISS = True
except ImportError:
    HAS_FAISS = False
    print("[WARN] faiss not installed. Please install: pip install faiss-gpu or faiss-cpu")

# 如果有 FAISS，导入自定义工具
if HAS_FAISS:
    from .faiss_utils import FAISSIndex, FAISSIndexFactory
else:
    # 定义空的类作为占位符
    class FAISSIndex:
        pass


    class FAISSIndexFactory:
        pass


class PatchCoreV2(torch.nn.Module):
    """
    PatchCore V2 — 完全 FAISS 加速版
    """

    def __init__(
            self,
            f_coreset: float = 0.01,
            eps_coreset: float = 0.90,
            k_nearest: int = 3,
            vanilla: bool = True,
            backbone: str = 'wide_resnet50_2',
            image_size: int = 224,
            use_faiss: bool = True,
            faiss_on_gpu: bool = False,
            faiss_index_type: str = 'auto',
            faiss_batch_size: int = 10000,
            multi_scale: bool = False,
            save_dir: str = None,
            use_local_model: bool = True,
            coreset_method: str = 'kmeans',  # 'farthest', 'kmeans', 'random'
    ):
        super(PatchCoreV2, self).__init__()

        self.f_coreset = f_coreset
        self.eps_coreset = eps_coreset
        self.k_nearest = k_nearest
        self.vanilla = vanilla
        self.backbone = backbone
        self.image_size = image_size
        self.use_faiss = use_faiss and HAS_FAISS
        self.faiss_on_gpu = faiss_on_gpu and HAS_FAISS
        self.faiss_index_type = faiss_index_type
        self.faiss_batch_size = faiss_batch_size
        self.multi_scale = multi_scale
        self.save_dir = save_dir
        self.use_local_model = use_local_model
        self.coreset_method = coreset_method
        self.faiss_index = None

        # 检测 GPU 可用性
        if HAS_FAISS:
            self._num_gpus = faiss.get_num_gpus() if HAS_FAISS else 0
        else:
            self._num_gpus = 0

        if self.faiss_on_gpu and self._num_gpus == 0:
            print("[WARN] No GPU available for FAISS, falling back to CPU")
            self.faiss_on_gpu = False

        print(f"[V2] FAISS: {'enabled' if self.use_faiss else 'disabled'}")
        print(f"[V2] FAISS GPU: {'enabled' if self.faiss_on_gpu else 'disabled'}")
        print(f"[V2] FAISS index type: {faiss_index_type if faiss_index_type != 'auto' else 'auto-selected'}")
        print(f"[V2] FAISS GPUs available: {self._num_gpus}")
        print(f"[V2] Coreset method: {coreset_method}")

        # ─── Hook 注册 ───
        def hook(module, input, output) -> None:
            self.features.append(output)

        # 加载 backbone 并注册 hook
        if vanilla:
            if use_local_model:
                # 使用本地 torchvision 模型
                import torchvision.models as models
                print(f"[V2] Loading {backbone} from torchvision.models...")
                if backbone == 'wide_resnet50_2':
                    self.model = models.wide_resnet50_2(pretrained=True)
                elif backbone == 'resnet50':
                    self.model = models.resnet50(pretrained=True)
                elif backbone == 'resnet101':
                    self.model = models.resnet101(pretrained=True)
                else:
                    # fallback to torch hub
                    self.model = torch.hub.load('pytorch/vision:v0.13.0', backbone, pretrained=True)
            else:
                # 从 torch hub 加载
                print(f"[V2] Loading {backbone} from torch hub...")
                self.model = torch.hub.load('pytorch/vision:v0.13.0', backbone, pretrained=True)

            # 注册 hooks
            self.model.layer2[-1].register_forward_hook(hook)
            self.model.layer3[-1].register_forward_hook(hook)
            if multi_scale:
                self.model.layer1[-1].register_forward_hook(hook)
        else:
            import clip
            self.model, _ = clip.load(backbone, device="cpu")
            self.model.visual.layer2[-1].register_forward_hook(hook)
            self.model.visual.layer3[-1].register_forward_hook(hook)
            if multi_scale:
                self.model.visual.layer1[-1].register_forward_hook(hook)

        # 冻结参数
        self.model.eval()
        for param in self.model.parameters():
            param.requires_grad = False

        self.memory_bank = None
        self.patch_avg = None
        self.patch_resize = None

    def forward(self, sample: tensor):
        self.features = []
        if self.vanilla:
            _ = self.model(sample)
        else:
            _ = self.model.visual(sample)
        return self.features

    def _extract_patches(self, feature_maps):
        """统一的 patch 提取方法，供 fit 和 predict 共用。"""
        if self.patch_avg is None or self.patch_resize is None:
            self.patch_avg = torch.nn.AvgPool2d(3, stride=1)
            fmap_size = feature_maps[0].shape[-2]
            self.patch_resize = torch.nn.AdaptiveAvgPool2d(fmap_size)

        resized = [self.patch_resize(self.patch_avg(f)) for f in feature_maps]
        patch = torch.cat(resized, 1)
        patch = patch.reshape(patch.shape[1], -1).T  # [N_patches, D]
        return patch

    def fit(self, train_dataloader: DataLoader, scale: int = 1) -> None:
        """训练：提取 patch → 构建 memory bank → coreset 子采样 → 构建 FAISS 索引。"""
        tot = len(train_dataloader) // scale
        counter = 0
        memory_bank_list = []

        for sample, _ in tqdm(train_dataloader, total=tot, desc="[V2] Extracting patches"):
            feature_maps = self(sample)
            patch = self._extract_patches(feature_maps)
            memory_bank_list.append(patch)
            counter += 1
            if counter > tot:
                break

        self.memory_bank = torch.cat(memory_bank_list, 0)  # [N, D]

        print(f"[V2] Memory bank before coreset: {self.memory_bank.shape}")

        # Coreset 子采样
        if self.f_coreset < 1:
            coreset_size = int(self.f_coreset * self.memory_bank.shape[0])
            print(f"[V2] Coreset size: {coreset_size}")

            # 根据方法选择采样策略
            if self.coreset_method == 'farthest':
                # 使用 FAISS 加速的最远点采样
                coreset_idx = get_coreset_v2(
                    self.memory_bank,
                    l=coreset_size,
                    eps=self.eps_coreset,
                    use_faiss=self.use_faiss,
                    faiss_on_gpu=self.faiss_on_gpu,
                )
            else:
                # 使用快速方法 (kmeans 或 random)
                coreset_idx = get_coreset_fast(
                    self.memory_bank,
                    l=coreset_size,
                    method=self.coreset_method,
                )

            self.memory_bank = self.memory_bank[coreset_idx]

        print(f"[V2] Memory bank after coreset: {self.memory_bank.shape}")

        # 构建 FAISS 索引（用于推理）
        if self.use_faiss:
            self._build_faiss_index()

        # 自动保存
        if self.save_dir is not None:
            self.save(self.save_dir)

    def _build_faiss_index(self):
        """构建 FAISS 索引（支持自动选择索引类型）"""
        if not HAS_FAISS:
            return

        features_np = self.memory_bank.cpu().numpy().astype(np.float32)
        n_samples, dim = features_np.shape

        print(f"[FAISS] Building index: {n_samples} samples, {dim} dims")
        start_time = time.time()

        # 自动选择索引类型
        if self.faiss_index_type == 'auto':
            # 根据数据规模自动选择
            self.faiss_index = FAISSIndexFactory.create_optimal_index(
                dim=dim,
                n_samples=n_samples,
                use_gpu=self.faiss_on_gpu,
                memory_limit_mb=1024,
            )
        else:
            self.faiss_index = FAISSIndex(
                dim=dim,
                use_gpu=self.faiss_on_gpu,
                index_type=self.faiss_index_type,
                nlist=min(100, int(np.sqrt(n_samples))),
                nprobe=10,
            )

        # 添加特征
        self.faiss_index.add(features_np)

        elapsed = time.time() - start_time
        print(f"[FAISS] Index built in {elapsed:.2f}s, {self.faiss_index.ntotal} vectors")
        print(f"[FAISS] Index on GPU: {self.faiss_index.is_gpu}")

    def _search_faiss(self, query, k=1, batch_size=None):
        """用 FAISS 搜索最近邻（支持批处理和自动内存优化）"""
        if not HAS_FAISS or self.faiss_index is None:
            raise RuntimeError("FAISS not available or index not built")

        if batch_size is None:
            batch_size = self.faiss_batch_size

        query_np = query.cpu().numpy().astype(np.float32)
        if query_np.ndim == 1:
            query_np = query_np.reshape(1, -1)

        # 使用批量搜索
        distances, indices = self.faiss_index.search_batched(
            query_np, k, num_threads=8
        )

        return (
            torch.from_numpy(distances).to(query.device),
            torch.from_numpy(indices).to(query.device),
        )

    @torch.no_grad()
    def predict(self, sample: tensor):
        """异常检测 + 定位（FAISS 加速版）"""
        # 第1步：提取 patch 特征
        feature_maps = self(sample)
        patch = self._extract_patches(feature_maps)  # [N, D]

        # 第2步：最近邻搜索（使用 FAISS 批处理）
        if self.use_faiss and self.faiss_index is not None:
            # 批量搜索
            dist_score, dist_score_idxs = self._search_faiss(patch, k=1)
            dist_score = dist_score.squeeze(-1)
            dist_score_idxs = dist_score_idxs.squeeze(-1)
        else:
            # 使用 torch.cdist（fallback）
            distances = torch.cdist(patch, self.memory_bank, p=2.0)
            dist_score, dist_score_idxs = torch.min(distances, dim=1)

        # 第3步：图像级异常分数 s*
        s_star = torch.max(dist_score)
        s_idx = torch.argmax(dist_score)
        m_test_star = patch[s_idx:s_idx + 1]
        m_star = self.memory_bank[dist_score_idxs[s_idx]:dist_score_idxs[s_idx] + 1]

        # 第4步：改进的权重修正（使用 FAISS 搜索 k 个最近邻）
        if self.use_faiss and self.faiss_index is not None:
            # 一次性搜索 k 个最近邻
            knn_dists, nn_idxs = self._search_faiss(m_star, k=self.k_nearest)
            knn_dists = knn_dists[0]
            nn_idxs = nn_idxs[0]
        else:
            knn_dists = torch.cdist(m_star, self.memory_bank, p=2.0)
            knn_dists, nn_idxs = knn_dists.topk(k=self.k_nearest, largest=False)
            knn_dists, nn_idxs = knn_dists[0], nn_idxs[0]

        # 取第2到第k个邻居
        m_star_neighbourhood = self.memory_bank[nn_idxs[1:]]
        w_denominator = torch.linalg.norm(m_test_star - m_star_neighbourhood, dim=1)

        # 改进的 softmax
        max_val = torch.max(torch.cat([s_star.unsqueeze(0), w_denominator]))
        exp_s = torch.exp(s_star - max_val)
        exp_neighbors = torch.exp(w_denominator - max_val)
        w = 1.0 - (exp_s / (exp_s + torch.sum(exp_neighbors)))
        s = w * s_star

        # 第5步：像素级定位热力图
        fmap_size = feature_maps[0].shape[-2:]
        segm_map = dist_score.view(1, 1, *fmap_size)
        segm_map = F.interpolate(
            segm_map,
            size=(self.image_size, self.image_size),
            mode='bilinear',
            align_corners=False,
        )
        segm_map = gaussian_blur_v2(segm_map)

        return s, segm_map

    @torch.no_grad()
    def predict_batch(self, samples: tensor):
        """批量预测多个样本（充分利用 FAISS GPU 并行）"""
        batch_size = samples.shape[0]
        results_s = []
        results_segm = []

        for i in range(batch_size):
            s, segm = self.predict(samples[i:i + 1])
            results_s.append(s)
            results_segm.append(segm)

        return torch.stack(results_s), torch.stack(results_segm)

    def evaluate(self, test_dataloader: DataLoader, batch_predict: bool = False):
        """评估：支持批量预测加速"""
        image_preds, image_labels = [], []
        pixel_preds, pixel_labels = [], []

        for batch in tqdm(test_dataloader, desc="[V2] Evaluating"):
            if len(batch) == 3:
                sample, mask, label = batch
            else:
                sample, mask, label = batch[0], batch[1], batch[2]

            image_labels.append(label)
            pixel_labels.extend(mask.flatten().numpy())

            if batch_predict and sample.shape[0] > 1:
                # 批量预测（多张图一起处理）
                scores, segm_maps = self.predict_batch(sample)
                for score, segm_map in zip(scores, segm_maps):
                    image_preds.append(score.cpu().numpy())
                    pixel_preds.extend(segm_map.flatten().numpy())
            else:
                # 单张预测
                for i in range(sample.shape[0]):
                    score, segm_map = self.predict(sample[i:i + 1])
                    image_preds.append(score.cpu().numpy())
                    pixel_preds.extend(segm_map.flatten().numpy())

        image_labels = np.stack(image_labels)
        image_preds = np.stack(image_preds)

        image_auroc = roc_auc_score(image_labels, image_preds)
        pixel_auroc = roc_auc_score(pixel_labels, pixel_preds)

        return image_auroc, pixel_auroc

    def save(self, save_dir: str):
        """保存模型（含 FAISS 索引）"""
        os.makedirs(save_dir, exist_ok=True)

        # 保存 memory bank
        torch.save(self.memory_bank.cpu(), os.path.join(save_dir, "memory_bank.pt"))

        # 保存 FAISS 索引（使用新的包装器）
        if self.use_faiss and self.faiss_index is not None and HAS_FAISS:
            faiss_path = os.path.join(save_dir, "faiss_index.index")
            self.faiss_index.save(faiss_path)
            # 保存索引配置
            index_config = {
                'type': self.faiss_index_type,
                'dim': self.memory_bank.shape[1],
                'use_gpu': self.faiss_on_gpu,
            }
            with open(os.path.join(save_dir, "faiss_config.pkl"), "wb") as f:
                pickle.dump(index_config, f)

        # 保存参数
        params = {
            'f_coreset': self.f_coreset,
            'eps_coreset': self.eps_coreset,
            'k_nearest': self.k_nearest,
            'vanilla': self.vanilla,
            'backbone': self.backbone,
            'image_size': self.image_size,
            'use_faiss': self.use_faiss,
            'faiss_on_gpu': self.faiss_on_gpu,
            'faiss_index_type': self.faiss_index_type,
            'faiss_batch_size': self.faiss_batch_size,
            'multi_scale': self.multi_scale,
            'coreset_method': self.coreset_method,
        }
        with open(os.path.join(save_dir, "params.pkl"), "wb") as f:
            pickle.dump(params, f)

        print(f"[V2] Model saved to {save_dir}")

    def load(self, load_dir: str, device='cpu'):
        """加载模型（含 FAISS 索引）"""
        # 加载 memory bank
        self.memory_bank = torch.load(
            os.path.join(load_dir, "memory_bank.pt"),
            map_location=device,
        )

        # 加载 FAISS 索引
        faiss_path = os.path.join(load_dir, "faiss_index.index")
        faiss_config_path = os.path.join(load_dir, "faiss_config.pkl")

        if self.use_faiss and HAS_FAISS and os.path.exists(faiss_path):
            # 读取配置
            if os.path.exists(faiss_config_path):
                with open(faiss_config_path, "rb") as f:
                    index_config = pickle.load(f)
                self.faiss_index_type = index_config.get('type', 'flat')

            # 创建索引并加载
            self.faiss_index = FAISSIndex(
                dim=self.memory_bank.shape[1],
                use_gpu=self.faiss_on_gpu,
                index_type=self.faiss_index_type,
            )
            self.faiss_index.load(faiss_path)
            print(f"[V2] FAISS index loaded, {self.faiss_index.ntotal} vectors")

        # 加载参数
        with open(os.path.join(load_dir, "params.pkl"), "rb") as f:
            params = pickle.load(f)
            for k, v in params.items():
                setattr(self, k, v)

        print(f"[V2] Model loaded from {load_dir}")
        print(f"[V2] Memory bank size: {self.memory_bank.shape}")
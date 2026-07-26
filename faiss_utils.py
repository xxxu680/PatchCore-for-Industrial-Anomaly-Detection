# faiss_utils.py
import torch
import numpy as np

try:
    import faiss

    HAS_FAISS = True
except ImportError:
    HAS_FAISS = False
    print("[WARN] faiss not installed. Please install: pip install faiss-gpu or faiss-cpu")


class FAISSIndex:
    """
    FAISS 索引包装器，支持 CPU/GPU 无缝切换。

    特性：
    1. 自动选择 CPU/GPU
    2. 支持多种索引类型 (Flat, IVF, HNSW)
    3. 批量搜索优化
    4. 内存高效管理
    """

    def __init__(
            self,
            dim: int,
            use_gpu: bool = False,
            index_type: str = 'flat',  # 'flat', 'ivf', 'hnsw'
            nlist: int = 100,  # IVF 聚类中心数
            nprobe: int = 10,  # IVF 搜索探针数
            hnsw_m: int = 32,  # HNSW 连接数
            use_float16: bool = True,  # GPU 半精度加速
    ):
        if not HAS_FAISS:
            raise ImportError("faiss not installed")

        self.dim = dim
        self.use_gpu = use_gpu and faiss.get_num_gpus() > 0
        self.index_type = index_type
        self.nlist = nlist
        self.nprobe = nprobe
        self.hnsw_m = hnsw_m
        self.use_float16 = use_float16
        self.index = None
        self.is_trained = False

        # 创建索引
        self._create_index()

        # GPU 配置
        if self.use_gpu:
            self.res = faiss.StandardGpuResources()
            if use_float16:
                self.res.setDefaultNullStreamAllDevices()
                self.res.setTempMemory(512 * 1024 * 1024)  # 512MB
            self.gpu_config = faiss.GpuIndexFlatConfig()
            self.gpu_config.useFloat16 = use_float16
            self.gpu_config.device = 0
            self._move_to_gpu()

    def _create_index(self):
        """创建指定类型的索引"""
        if self.index_type == 'flat':
            self.index = faiss.IndexFlatL2(self.dim)
            self.is_trained = True

        elif self.index_type == 'ivf':
            # IVF 需要训练，使用更高效的索引
            quantizer = faiss.IndexFlatL2(self.dim)
            self.index = faiss.IndexIVFFlat(quantizer, self.dim, self.nlist)
            self.is_trained = False

        elif self.index_type == 'hnsw':
            # HNSW 图索引，无需训练
            self.index = faiss.IndexHNSWFlat(self.dim, self.hnsw_m)
            self.is_trained = True
            # HNSW 搜索参数
            self.index.hnsw.efSearch = 64

        else:
            raise ValueError(f"Unknown index_type: {self.index_type}")

        # 设置搜索参数
        if hasattr(self.index, 'nprobe'):
            self.index.nprobe = self.nprobe

    def _move_to_gpu(self):
        """将索引移动到 GPU"""
        if self.use_gpu and faiss.get_num_gpus() > 0:
            if self.index_type == 'flat':
                self.index = faiss.index_cpu_to_gpu(
                    self.res, 0, self.index
                )
            elif self.index_type == 'ivf':
                # IVF 需要先训练再移动
                self.index = faiss.index_cpu_to_gpu(
                    self.res, 0, self.index
                )
            elif self.index_type == 'hnsw':
                self.index = faiss.index_cpu_to_gpu(
                    self.res, 0, self.index
                )

    def add(self, features: np.ndarray):
        """添加特征到索引"""
        if features.dtype != np.float32:
            features = features.astype(np.float32)

        # 确保特征维度正确
        if features.shape[1] != self.dim:
            raise ValueError(f"Feature dim {features.shape[1]} != index dim {self.dim}")

        # IVF 需要先训练
        if self.index_type == 'ivf' and not self.is_trained:
            self.index.train(features)
            self.is_trained = True

        self.index.add(features)
        return len(features)

    def search(self, query: np.ndarray, k: int = 1, batch_size: int = 10000):
        """
        批量搜索最近邻

        参数:
            query: [N, D] 查询特征
            k: 返回的最近邻数量
            batch_size: 批处理大小（内存优化）
        """
        if query.dtype != np.float32:
            query = query.astype(np.float32)

        if query.ndim == 1:
            query = query.reshape(1, -1)

        n = query.shape[0]

        # 小批量搜索
        if n > batch_size:
            all_distances = []
            all_indices = []
            for i in range(0, n, batch_size):
                batch = query[i:i + batch_size]
                distances, indices = self.index.search(batch, k)
                all_distances.append(distances)
                all_indices.append(indices)
            distances = np.vstack(all_distances)
            indices = np.vstack(all_indices)
        else:
            distances, indices = self.index.search(query, k)

        return distances, indices

    def search_batched(self, query: np.ndarray, k: int = 1, num_threads: int = 8):
        """
        使用多线程并行搜索（CPU 优化）
        """
        if self.use_gpu:
            return self.search(query, k)

        # CPU 多线程优化
        faiss.omp_set_num_threads(num_threads)

        if query.dtype != np.float32:
            query = query.astype(np.float32)

        if query.ndim == 1:
            query = query.reshape(1, -1)

        distances, indices = self.index.search(query, k)
        return distances, indices

    def remove(self, ids: np.ndarray):
        """删除指定 ID 的向量（仅支持 IDMap 索引）"""
        if hasattr(self.index, 'remove_ids'):
            # 需要 IDMap 包装
            if not isinstance(self.index, faiss.IndexIDMap):
                self.index = faiss.IndexIDMap(self.index)
            self.index.remove_ids(ids)
        else:
            raise NotImplementedError("This index type does not support removal")

    def to_gpu(self):
        """将索引移到 GPU"""
        if not self.use_gpu and faiss.get_num_gpus() > 0:
            self.use_gpu = True
            self.res = faiss.StandardGpuResources()
            self._move_to_gpu()

    def to_cpu(self):
        """将索引移到 CPU"""
        if self.use_gpu:
            self.index = faiss.index_gpu_to_cpu(self.index)
            self.use_gpu = False

    def save(self, path: str):
        """保存索引"""
        if self.use_gpu:
            index_cpu = faiss.index_gpu_to_cpu(self.index)
        else:
            index_cpu = self.index
        faiss.write_index(index_cpu, path)

    def load(self, path: str):
        """加载索引"""
        self.index = faiss.read_index(path)
        if self.use_gpu:
            self._move_to_gpu()
        self.is_trained = True

    @property
    def ntotal(self):
        return self.index.ntotal

    @property
    def is_gpu(self):
        return self.use_gpu


class FAISSIndexFactory:
    """FAISS 索引工厂，自动选择最优索引类型"""

    @staticmethod
    def create_optimal_index(
            dim: int,
            n_samples: int,
            use_gpu: bool = False,
            memory_limit_mb: int = 1024,
    ) -> FAISSIndex:
        """
        根据数据规模自动选择最优索引类型

        参数:
            dim: 特征维度
            n_samples: 样本数量
            use_gpu: 是否使用 GPU
            memory_limit_mb: 内存限制 (MB)
        """
        # 估算内存需求
        # Flat: 4 * dim * n_samples bytes
        mem_required_mb = (4 * dim * n_samples) / (1024 * 1024)

        if mem_required_mb > memory_limit_mb:
            # 内存不足，使用 IVF
            nlist = min(100, int(np.sqrt(n_samples)))
            print(f"[FAISS] Using IVF index (nlist={nlist}, mem={mem_required_mb:.1f}MB)")
            return FAISSIndex(
                dim=dim,
                use_gpu=use_gpu,
                index_type='ivf',
                nlist=nlist,
                nprobe=min(10, nlist)
            )
        elif n_samples > 100000:
            # 大数据集，使用 IVF 提高速度
            nlist = min(100, int(np.sqrt(n_samples)))
            print(f"[FAISS] Using IVF index (nlist={nlist})")
            return FAISSIndex(
                dim=dim,
                use_gpu=use_gpu,
                index_type='ivf',
                nlist=nlist
            )
        else:
            # 小数据集，使用 Flat 索引（精确搜索）
            print(f"[FAISS] Using Flat index (exact search)")
            return FAISSIndex(
                dim=dim,
                use_gpu=use_gpu,
                index_type='flat'
            )
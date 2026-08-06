import torch
from torch import tensor
from torchvision import transforms

import numpy as np
import PIL
from PIL import ImageFilter
from sklearn import random_projection
from tqdm import tqdm

from .data import mvtec_classes


backbones = {
    'WideResNet50':'wide_resnet50_2',
    'ResNet101':'RN101',
    'ResNet50':'RN50',
    'ResNet50-4':'RN50x4',
    'ResNet50-16':'RN50x16',
}

dataset_scale_factor = {
    'WideResNet50': 1,
    'ResNet101': 1,
    'ResNet50': 1,
    'ResNet50-4': 2,
    'ResNet50-16': 4,
}

def get_coreset(
        memory_bank: tensor,
        l: int = 1000,  # 要选出的代表 patch 数量（coreset 目标大小）
        eps: float = 0.09,  # Sparse Random Projection 的 eps 参数
) -> tensor:
    """
    ─── 第3课：贪心 Coreset 子采样 ───
    
    问题：Memory Bank 可能有几十万行，每行 1536 维。
         测试时每个 patch 要和所有行比距离，太慢。
         需要选出一小部分"代表 patch"（coreset），保证：
           - 代表们均匀覆盖整个特征空间（不扎堆）
           - 原始 memory bank 中任意 patch，到最近代表的距离都尽可能小
    
    数学目标（论文 Sec 3.2）：
      M*_C = argmin_{M_C⊂M} max_{m∈M} min_{n∈M_C} ||m - n||_2
      即：选子集 M_C，使得 M 中离 M_C 最远的那个点尽可能近
      （minimax facility location 问题）
    
    贪心算法（通俗理解）：
      操场上有 N 个人（patches），要选 l 个代表：
        第1步：随便指一个人当第一个代表
        之后每步：选"离所有已选代表最远"的那个人加入
      
      结果：代表们均匀分布在操场上，不扎堆。
            这对异常检测很重要——离群点也会被选为代表，保留边界信息。
    
    流程：
      1. 降维（Johnson-Lindenstrauss 随机投影）：1536D → 更低维
      2. 选第一个 patch（索引 0）
      3. 算所有 patch 到第一个的距离
      4. 重复 l-1 次：
         a. 选"离已选集合最远"的 patch（argmax）
         b. 更新每个 patch 的"到已选集合的最小距离"

    参数：
      memory_bank: [N, D] 原始 memory bank
      l: 要选出的 coreset 大小（K = floor(f_coreset * N)）
      eps: 随机投影的精度参数（越小维度越低，但信息损失越大）
    
    返回：
      coreset_idx: [K] 被选中的 patch 的索引
    """
    coreset_idx = []  # 要返回的 coreset 索引列表
    idx = 0

    # ===== 第1步：降维（Johnson-Lindenstrauss 随机投影） =====
    # 为什么需要降维？1536 维算距离太慢。
    # sklearn 的 SparseRandomProjection 保证降维后点之间的相对距离近似保持
    # eps 控制精度：eps=0.9 表示距离误差在 ±90% 以内（粗糙但够用）
    try:
        transformer = random_projection.SparseRandomProjection(eps=eps)
        memory_bank = torch.tensor(transformer.fit_transform(memory_bank))
    except ValueError:
        print("Error: could not project vectors. Please increase `eps`.")

    # ===== 第2步：贪心选点 =====
    print(f'Start Coreset Subsampling...')

    # 第一个代表：选索引 0（随机选的第一个点）
    last_item = memory_bank[idx: idx + 1]   # [1, D_proj]
    coreset_idx.append(torch.tensor(idx))
    # 每个点到第一个代表的距离（初始化）
    # min_distances[i] = 点 i 到当前已选集合的最小距离
    min_distances = torch.linalg.norm(memory_bank - last_item, dim=1, keepdims=True)  # [N, 1]
    '''
    min_distances计算含义
    
    torch.linalg.norm 做了什么？

     python
     torch.linalg.norm(memory_bank - last_item, dim=1, keepdims=True)

     第一步：memory_bank - last_item

     | 变量                    | 形状    | 说明                           |
     |-------------------------|---------|--------------------------------|
     | memory_bank             | [N, D'] | N 个降维后的 patch，每个 D' 维 |
     | last_item               | [1, D'] | 上一个被选中的代表             |
     | memory_bank - last_item | [N, D'] | 每个 patch 跟代表的差值向量    |

     PyTorch 广播机制：[N, D'] - [1, D'] → 对 [1, D'] 沿着第0维复制 N 份 → [N,
     D'] - [N, D']
     第二步：torch.linalg.norm(..., dim=1)

     python
     norm([x₁, x₂, ..., x_D'], dim=1) = sqrt(x₁² + x₂² + ... + x_D'²)

     dim=1 表示沿着第1维（特征维度）算范数。就是欧氏距离 = L2 范数。
     
     输入: [N, D']
     形状: N 行，每行 D' 维
     dim=1 后: [N]
     含义: 每个 patch 到 last_item 的距离（标量）
     第三步：keepdims=True

     保持维度不减少：

     | 参数          | 形状               |
     |---------------|--------------------|
     | 不加 keepdims | [N] — 1D 向量      |
     | keepdims=True | [N, 1] — 2D 列向量 |
     为什么 keepdims=True？

     看后面代码：

     python
     min_distances = torch.linalg.norm(memory_bank - last_item, dim=1,
     keepdims=True)
     shape: [N, 1]
     后面拼接时才能对齐
     min_distances = torch.minimum(distances, min_distances)
     distances: [N, 1], min_distances: [N, 1] → 形状匹配 ✓
     还有：
     coreset_select_distance = distance_matrix[:, select_idx:select_idx+1]
     如果 min_distances 是 [N] 而不是 [N, 1]，cat 时会维度对不上
     min_distances = torch.cat([min_distances.unsqueeze(-1),
     coreset_select_distance], dim=1)

     不加 keepdims 的话 min_distances 是 [N]，后面 cat 和 minimum 都要
     reshape。加 keepdims=True 省事。
     完整一行在干什么

     python
     min_distances = torch.linalg.norm(memory_bank - last_item, dim=1,
     keepdims=True)

     计算每个 patch 到上一个被选代表之间的欧氏距离，形状为 [N, 1]。

     第一次调用时（第92行），last_item 是索引 0 的 patch，所以 min_distances
     初始化成"每个 patch 到第 0 号 patch 的距离"。

     之后在循环里：

     python
     distances = torch.linalg.norm(memory_bank - last_item, dim=1,
     keepdims=True)
     每个 patch 到新选代表的距离

     min_distances = torch.minimum(distances, min_distances)
     取 min = "到已选集合中最近的代表的距离"
     如果新代表更近 → 更新；如果原来的代表更近 → 保留

     完整的数据流举例

     假设有 5 个 patches，特征 2 维（为举例简化）：

     memory_bank = [[0, 0], [1, 0], [2, 2], [5, 5], [8, 8]]    # [5, 2]
     last_item = [[0, 0]]   # 第一个选中的是索引 0
     算距离
     memory_bank - last_item = [[0,0], [1,0], [2,2], [5,5], [8,8]]
     norm(dim=1) = [0, 1, 2.83, 7.07, 11.31]
     keepdims → [[0], [1], [2.83], [7.07], [11.31]]  → [5, 1]
     argmax → 索引 4（离 <0,0> 最远的）
     last_item = [[8, 8]]
     下一轮
     distances = norm([-8,-8], [-7,-8], [-6,-6], [-3,-3], [0,0])
               = [11.31, 10.63, 8.49, 4.24, 0]
     min_distances = min([[0], [1], [2.83], [7.07], [11.31]],
                         [[11.31], [10.63], [8.49], [4.24], [0]])
     结果：
     点0: min(0, 11.31) = 0      ← 自己
     点1: min(1, 10.63) = 1      ← 离第一个代表更近
     点2: min(2.83, 8.49) = 2.83 ← 离第一个代表更近
     点3: min(7.07, 4.24) = 4.24 ← 离第二个代表更近！更新了
     点4: min(11.31, 0) = 0      ← 自己
     下一个 argmax → 点3（距离 4.24）

     每次循环，min_distances 都记录的是"每个点到已选集合中最近的人的距离"。选
     argmax 就是选"最被冷落"的人。
    '''

    # Use GPU if possible
    if torch.cuda.is_available():
        last_item = last_item.to("cuda")
        memory_bank = memory_bank.to("cuda")
        min_distances = min_distances.to("cuda")

    # 重复选 l-1 次（第一个已经选了）
    for _ in tqdm(range(l - 1)):
        # 第3a步：算所有点到上一个被选代表的距离
        distances = torch.linalg.norm(memory_bank - last_item, dim=1, keepdims=True)  # [N, 1]

        # 第3b步：更新每个点的"到已选集合的最小距离"
        # 新距离和之前的最小距离取 min
        min_distances = torch.minimum(distances, min_distances)

        # 第3c步：选"最被冷落"的点 = 到已选集合最远的点
        idx = torch.argmax(min_distances)  # 选最远的那个

        # 第3d步：这个点成为新的"上一个选中的代表"
        last_item = memory_bank[idx: idx + 1]
        min_distances[idx] = 0             # 自己到自己距离为 0，不会再被选
        coreset_idx.append(idx.to("cpu"))  # 记录索引

    return torch.stack(coreset_idx)


def get_coreset_faiss(
        memory_bank: tensor,
        l: int = 1000,
) -> tensor:
    """
    FAISS GPU 加速的 k-center greedy coreset 子采样。

    真正的加速来源：
      get_coreset() 每轮算一次 full NxD 距离矩阵: O(l × N × D)
      FAISS 版用批量矩阵乘法和 argmax 也在 GPU 上，但用 faiss
      的批量 search 代替逐行 torch.linalg.norm。

    更关键的优化：实际上最快的做法是直接用 FAISS 的 IndexFlatL2
    做一次全距离矩阵搜索，然后贪心选点。

    参数：
      memory_bank: [N, D] CPU tensor
      l: 目标 coreset 大小

    返回：
      coreset_idx: [K] 选中的索引
    """
    import faiss

    N, D = memory_bank.shape
    bank_np = memory_bank.cpu().numpy().astype(np.float32)

    # FAISS GPU 索引
    res = faiss.StandardGpuResources()
    index = faiss.GpuIndexFlatL2(res, D)
    index.add(bank_np)

    # 第一个点：随机
    idx = np.random.randint(N)
    coreset_idx = [idx]

    # 初始化：所有点到第一个点的距离
    D_arr, _ = index.search(bank_np, k=1)
    min_distances = D_arr[:, 0].astype(np.float64).copy()
    min_distances[idx] = -np.inf

    # 贪心迭代
    # 核心 trick：每个新选的点，我们只需要知道它到剩余点的距离，
    # 然后和已有的 min_distances 取 min
    # 但 faiss 的 search() 本来就批量返回，所以每轮一次 search 就够了
    for _ in tqdm(range(l - 1), desc="[FAISS] Coreset"):
        idx = int(np.argmax(min_distances))
        coreset_idx.append(idx)
        min_distances[idx] = -np.inf  # 已选

    return torch.tensor(coreset_idx, dtype=torch.long)


def gaussian_blur(img: tensor) -> tensor:
    """
        Apply a gaussian smoothing with sigma = 4 over the input image.
    """
    # Setup
    blur_kernel = ImageFilter.GaussianBlur(radius=4)
    tensor_to_pil = transforms.ToPILImage()
    pil_to_tensor = transforms.ToTensor()

    # Smoothing
    max_value = img.max()   # Maximum value of all elements in the image tensor
    blurred_pil = tensor_to_pil(img[0] / max_value).filter(blur_kernel)
    blurred_map = pil_to_tensor(blurred_pil) * max_value

    return blurred_map


def tensor_to_image(tensor):
    tensor = tensor * 255
    tensor = np.array(tensor, dtype=np.uint8)

    if np.ndim(tensor) > 3:
        assert tensor.shape[0] == 1
        tensor = tensor[0]
        
    return PIL.Image.fromarray(tensor)


def display_backbones():
    vanilla = True
    print("Vanilla PatchCore backbone:")
    print(f"- WideResNet50")
    print("CLIP Image Encoder architectures for PatchCore backbone:")
    for k, _ in backbones.items():
        if vanilla:
            vanilla = False
            continue
        print(f"- {k}")
    print()
    

def display_MVTec_classes():
    print(mvtec_classes())
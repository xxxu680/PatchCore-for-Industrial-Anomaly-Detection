import os
from os.path import isdir
import tarfile
import wget
import ssl
from pathlib import Path
from PIL import Image

from torch import tensor
from torchvision.datasets import ImageFolder
from torchvision import transforms
from torch.utils.data import DataLoader


# ─── 第5课：MVTec AD 数据集 ───
#
# MVTec AD: 工业异常检测的标准基准数据集
# 15 个类别：10 个物体（bottle, cable, capsule, hazelnut, metal_nut, 
#             pill, screw, toothbrush, transistor, zipper）
#            + 5 个纹理（carpet, grid, leather, tile, wood）
#
# 目录结构：
#   datasets/bottle/
#     train/good/          ← 训练：只有良品图
#     test/good/           ← 测试：良品图
#     test/broken_large/   ← 测试：缺陷图（多种缺陷类型）
#     test/broken_small/
#     ground_truth/broken_large/  ← 缺陷的 mask（像素级标注）
#       000_mask.png
#
# 每类训练图：几十~几百张良品
# 每类测试图：几十张良品 + 几十~上百张缺陷
# 图片分辨率：700×700 ~ 1024×1024

# Parameters
DATASETS_PATH = Path("E:/dataset/mvtec/mvtec/mvtec_anomaly_detection")
DEFAULT_SIZE = 224
DEFAULT_RESIZE = 256

IMAGENET_MEAN = tensor([.485, .456, .406])  
IMAGENET_STD = tensor([.229, .224, .225]) 
CLIP_MEAN = tensor([.481, .457, .408])
CLIP_STD = tensor([.268, .261, .275])

class_links = {
    "bottle": "https://www.mydrive.ch/shares/38536/3830184030e49fe74747669442f0f282/download/420937370-1629951468/bottle.tar.xz",
    "cable": "https://www.mydrive.ch/shares/38536/3830184030e49fe74747669442f0f282/download/420937413-1629951498/cable.tar.xz",
    "capsule": "https://www.mydrive.ch/shares/38536/3830184030e49fe74747669442f0f282/download/420937454-1629951595/capsule.tar.xz",
    "carpet": "https://www.mydrive.ch/shares/38536/3830184030e49fe74747669442f0f282/download/420937484-1629951672/carpet.tar.xz",
    "grid": "https://www.mydrive.ch/shares/38536/3830184030e49fe74747669442f0f282/download/420937487-1629951814/grid.tar.xz",
    "hazelnut": "https://www.mydrive.ch/shares/38536/3830184030e49fe74747669442f0f282/download/420937545-1629951845/hazelnut.tar.xz",
    "leather": "https://www.mydrive.ch/shares/38536/3830184030e49fe74747669442f0f282/download/420937607-1629951964/leather.tar.xz",
    "metal_nut": "https://www.mydrive.ch/shares/38536/3830184030e49fe74747669442f0f282/download/420937637-1629952063/metal_nut.tar.xz",
    "pill": "https://www.mydrive.ch/shares/43421/11a215a5749fcfb75e331ddd5f8e43ee/download/420938129-1629953099/pill.tar.xz",
    "screw": "https://www.mydrive.ch/shares/38536/3830184030e49fe74747669442f0f282/download/420938130-1629953152/screw.tar.xz",
    "tile": "https://www.mydrive.ch/shares/38536/3830184030e49fe74747669442f0f282/download/420938133-1629953189/tile.tar.xz",
    "toothbrush": "https://www.mydrive.ch/shares/38536/3830184030e49fe74747669442f0f282/download/420938134-1629953256/toothbrush.tar.xz",
    "transistor": "https://www.mydrive.ch/shares/38536/3830184030e49fe74747669442f0f282/download/420938166-1629953277/transistor.tar.xz",
    "wood": "https://www.mydrive.ch/shares/38536/3830184030e49fe74747669442f0f282/download/420938383-1629953354/wood.tar.xz",
    "zipper": "https://www.mydrive.ch/shares/38536/3830184030e49fe74747669442f0f282/download/420938385-1629953449/zipper.tar.xz"
}


def mvtec_classes():
    return [ 
        "bottle", 
        "cable", 
        "capsule", 
        "carpet", 
        "grid", 
        "hazelnut", 
        "leather", 
        "metal_nut", 
        "pill", 
        "screw", 
        "tile",
        "toothbrush", 
        "transistor", 
        "wood", 
        "zipper"
    ]


class MVTecDataset:
    """
    MVTec 数据集顶层封装。
    
    职责：
      1. 检查本地 datasets/<cls>/ 是否存在，不存在则自动下载
      2. 创建训练集和测试集的 Dataset 对象
      3. 提供 get_dataloaders() 返回 DataLoader
    
    用法：
      train_dl, test_dl = MVTecDataset('bottle', size=224, vanilla=True).get_dataloaders()
    
    参数：
      cls: MVTec 类别名（'bottle', 'cable', ...）
      size: 图片裁剪后的尺寸（默认 224）
      vanilla: True=ImageNet归一化, False=CLIP归一化
    """
    def __init__(
            self, 
            cls: str, 
            size: int = DEFAULT_SIZE, 
            vanilla: bool = True,
    ):
        assert cls in mvtec_classes()

        # Parameters
        self.cls = cls
        self.size = size  
        
        # Download data
        self.check_and_download_cls()

        # Build datasets
        if vanilla:
            resize = DEFAULT_RESIZE
        else:   # CLIP
            resize = size

        self.train_ds = MVTecTrainDataset(cls, size, resize, vanilla)
        self.test_ds = MVTecTestDataset(cls, size, resize, vanilla)


    def check_and_download_cls(self):
        """
            If the expected dataset path is not found, 
            download the dataset inside /dataset.
        """

        if not isdir(DATASETS_PATH / self.cls):
            print(f"Class '{self.cls}' has not been found in '{DATASETS_PATH}/'. Downloading... \n")
            
            ssl._create_default_https_context = ssl._create_unverified_context
            wget.download(class_links[self.cls]) # Downoad of the zipped dataset
            with tarfile.open(f"{self.cls}.tar.xz") as tar: # Unzip
                tar.extractall(DATASETS_PATH)
            os.remove(f"{self.cls}.tar.xz") # Clean up
            
            print(f"Correctly Downloaded \n")

        else:
            print(f"Class '{self.cls}' has been found in '{DATASETS_PATH}/'\n")


    def get_datasets(self):
        """
            Returns as tuple:
            - train dataset (MVTecTrainDataset class)
            - test dataset (MVTecTestDataset class)
        """
        return self.train_ds, self.test_ds


    def get_dataloaders(self):
        """
            Returns as tuple:
            - train dataloader (torch.utils.data.DataLoader class)
            - test dataloader (torch.utils.data.DataLoader class)
        """
        return DataLoader(self.train_ds), DataLoader(self.test_ds)


def _convert_image_to_rgb(image):
    return image.convert("RGB")


class MVTecTrainDataset(ImageFolder):
    """
    训练集：只从 train/good/ 加载良品图。
    
    预处理流程（Vanilla模式为例）：
      输入图片（原图 ~700×700~1024×1024）
        → Resize(256)              缩放到 256×256（保持宽高比）
        → CenterCrop(224)          中心裁剪到 224×224
        → ToTensor()               [0,255] uint8 → [0,1] float, [H,W,C]→[C,H,W]
        → Normalize(ImageNet)      (x - mean)/std, 使数据分布≈N(0,1)
    
    CLIP 模式差异：
      - Resize 用 BICUBIC 插值（CLIP 训练时的规范）
      - 多一步 _convert_image_to_rgb（处理 RGBA/RGB 兼容）
      - 用 CLIP 的 mean/std: (0.481, 0.457, 0.408) / (0.268, 0.261, 0.275)
    
    为什么用 ImageNet 的归一化参数？
      WideResNet50 是在 ImageNet 上预训练的，它的"预期输入"就是
      ImageNet 的 mean/std。不用它的话，预训练特征的质量会下降。
    """
    def __init__(
            self, 
            cls: str, 
            size: int, 
            resize: int = DEFAULT_RESIZE, 
            vanilla: bool = True,
    ):
        # Vanilla/CLIP image pre-processing
        if vanilla:
            transform = transforms.Compose([        
                transforms.Resize(resize),
                transforms.CenterCrop(size),
                transforms.ToTensor(),
                transforms.Normalize(IMAGENET_MEAN, IMAGENET_STD), 
            ])     
        else:
            transform = transforms.Compose([
                transforms.Resize(resize, interpolation=transforms.InterpolationMode.BICUBIC),
                transforms.CenterCrop(size),
                _convert_image_to_rgb,
                transforms.ToTensor(),
                transforms.Normalize(CLIP_MEAN, CLIP_STD),
            ])

        # Parameters
        super().__init__(
                root = DATASETS_PATH / cls / "train",
                transform = transform )
        self.cls = cls
        self.size = size


class MVTecTestDataset(ImageFolder):
    """
    测试集：从 test/ 加载良品 + 缺陷图。
    
    和训练集的主要区别：
      1. 子文件夹不只是 good/，还有 broken_large/、scratch/ 等
      2. __getitem__ 返回 (sample, mask, label) 三元组
      3. 如果是 good/ 子文件夹 → mask 是全 0（没有缺陷区域）
      4. 如果是缺陷子文件夹 → 从 ground_truth/ 加载对应的 mask
    
    Mask（ground truth）加载逻辑：
      缺陷图路径：    datasets/bottle/test/broken_large/000.png
      对应 mask 路径：datasets/bottle/ground_truth/broken_large/000_mask.png
      替换规则：
        path.replace("test", "ground_truth")        → 换文件夹
        path.replace(".png", "_mask.png")            → 改文件名
      
      Mask 值：0=正常像素, 1=缺陷区域
    
    返回值：
      sample: [3, 224, 224]   归一化后的图片
      mask: [1, 224, 224]     缺陷分割图（0/1 二值）
      label: 标量             0=良品, 1=缺陷
    """
    def __init__(
            self, 
            cls: str, 
            size: int, 
            resize: int = DEFAULT_RESIZE, 
            vanilla: bool = True,
    ):

        # Vanilla/CLIP image and mask pre-processing
        if vanilla:
            transform = transforms.Compose([         # Image transform
                transforms.Resize(resize, interpolation=transforms.InterpolationMode.BICUBIC),
                transforms.CenterCrop(size),  
                transforms.ToTensor(),  
                transforms.Normalize(IMAGENET_MEAN, IMAGENET_STD), 
            ])
            target_transform = transforms.Compose([  # Mask transform
                transforms.Resize(resize, interpolation=transforms.InterpolationMode.NEAREST),
                transforms.CenterCrop(size), 
                transforms.ToTensor(),
            ])
        else:
            transform  = transforms.Compose([        # Image transform
                transforms.Resize(resize, interpolation=transforms.InterpolationMode.BICUBIC),
                transforms.CenterCrop(size),
                _convert_image_to_rgb,
                transforms.ToTensor(),
                transforms.Normalize(CLIP_MEAN, CLIP_STD),
            ])

            target_transform = transforms.Compose([  # Mask transform
                transforms.Resize(resize, interpolation=transforms.InterpolationMode.NEAREST),
                transforms.CenterCrop(size),
                _convert_image_to_rgb, 
                transforms.ToTensor(),
            ])

        # Parameters
        super().__init__(
            root=DATASETS_PATH / cls / "test",
            transform = transform,
            target_transform = target_transform
        )

        self.cls = cls
        self.size = size


    def __getitem__(self, index):
        path, _ = self.samples[index]
        sample = self.loader(path)

        if "good" in path:                                      # 良品图
            mask = Image.new('L', (self.size, self.size))       # 空 mask（全0）
            sample_class = 0
        else:                                                   # 缺陷图
            mask_path = path.replace("test", "ground_truth")    # 从 test/ → ground_truth/
            mask_path = mask_path.replace(".png", "_mask.png")  # 000.png → 000_mask.png
            mask = self.loader(mask_path)                       # 加载 mask 图片
            sample_class = 1

        # 对图片和 mask 分别做 transform
        if self.transform is not None:
            sample = self.transform(sample)  
        if self.target_transform is not None:
            mask = self.target_transform(mask)
        '''
        sample: [3, 224, 224]  归一化图片
        mask[:1]: [1, 224, 224]  取第1通道（mask是灰度图，只有1个通道）
        sample_class: 标量  0=良品, 1=缺陷
        '''
        return sample, mask[:1], sample_class


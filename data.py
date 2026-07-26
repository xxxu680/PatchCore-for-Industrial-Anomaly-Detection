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


# ─── MVTec AD 数据集配置 ───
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
        "bottle", "cable", "capsule", "carpet", "grid",
        "hazelnut", "leather", "metal_nut", "pill", "screw",
        "tile", "toothbrush", "transistor", "wood", "zipper"
    ]


class MVTecDataset:
    """MVTec 数据集顶层封装（同 v1）。"""
    def __init__(self, cls: str, size: int = DEFAULT_SIZE, vanilla: bool = True):
        assert cls in mvtec_classes()
        self.cls = cls
        self.size = size
        self.check_and_download_cls()

        if vanilla:
            resize = DEFAULT_RESIZE
        else:
            resize = size

        self.train_ds = MVTecTrainDataset(cls, size, resize, vanilla)
        self.test_ds = MVTecTestDataset(cls, size, resize, vanilla)

    def check_and_download_cls(self):
        if not isdir(DATASETS_PATH / self.cls):
            print(f"Downloading {self.cls}...")
            ssl._create_default_https_context = ssl._create_unverified_context
            wget.download(class_links[self.cls])
            with tarfile.open(f"{self.cls}.tar.xz") as tar:
                tar.extractall(DATASETS_PATH)
            os.remove(f"{self.cls}.tar.xz")

    def get_datasets(self):
        return self.train_ds, self.test_ds

    def get_dataloaders(self):
        return DataLoader(self.train_ds), DataLoader(self.test_ds)


def _convert_image_to_rgb(image):
    return image.convert("RGB")


class MVTecTrainDataset(ImageFolder):
    """训练集（良品图）。"""
    def __init__(self, cls: str, size: int, resize: int = DEFAULT_RESIZE, vanilla: bool = True):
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

        super().__init__(
            root=DATASETS_PATH / cls / "train",
            transform=transform,
        )


class MVTecTestDataset(ImageFolder):
    """测试集（良品+缺陷图+mask）。"""
    def __init__(self, cls: str, size: int, resize: int = DEFAULT_RESIZE, vanilla: bool = True):
        if vanilla:
            transform = transforms.Compose([
                transforms.Resize(resize, interpolation=transforms.InterpolationMode.BICUBIC),
                transforms.CenterCrop(size),
                transforms.ToTensor(),
                transforms.Normalize(IMAGENET_MEAN, IMAGENET_STD),
            ])
            target_transform = transforms.Compose([
                transforms.Resize(resize, interpolation=transforms.InterpolationMode.NEAREST),
                transforms.CenterCrop(size),
                transforms.ToTensor(),
            ])
        else:
            transform = transforms.Compose([
                transforms.Resize(resize, interpolation=transforms.InterpolationMode.BICUBIC),
                transforms.CenterCrop(size),
                _convert_image_to_rgb,
                transforms.ToTensor(),
                transforms.Normalize(CLIP_MEAN, CLIP_STD),
            ])
            target_transform = transforms.Compose([
                transforms.Resize(resize, interpolation=transforms.InterpolationMode.NEAREST),
                transforms.CenterCrop(size),
                _convert_image_to_rgb,
                transforms.ToTensor(),
            ])

        super().__init__(
            root=DATASETS_PATH / cls / "test",
            transform=transform,
            target_transform=target_transform,
        )
        self.size = size

    def __getitem__(self, index):
        path, _ = self.samples[index]
        sample = self.loader(path)

        if "good" in path:
            mask = Image.new('L', (self.size, self.size))
            sample_class = 0
        else:
            mask_path = path.replace("test", "ground_truth")
            mask_path = mask_path.replace(".png", "_mask.png")
            mask = self.loader(mask_path)
            sample_class = 1

        if self.transform is not None:
            sample = self.transform(sample)
        if self.target_transform is not None:
            mask = self.target_transform(mask)

        return sample, mask[:1], sample_class

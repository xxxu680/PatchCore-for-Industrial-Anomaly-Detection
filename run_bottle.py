"""启动脚本：跑 PatchCore bottle 类别"""
from libv2.run import run_model

if __name__ == "__main__":
    run_model(classes=["bottle"], backbone="ResNet50", faiss_on_gpu=True)

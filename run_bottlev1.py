"""启动脚本：跑 PatchCore bottle 类别"""
from lib.run import run_model

if __name__ == "__main__":
    # run_model(classes=["bottle"], backbone="ResNet50")
    run_model(classes=["bottle"], backbone="WideResNet50")

# -*- coding: utf-8 -*-
"""YOLO11-OBB 训练：黑框(01) 检测"""
import os
import sys

# ultralytics 首次运行会联网检查更新/下载字体，网络不通会卡死
os.environ.setdefault("YOLO_OFFLINE", "1")
os.environ.setdefault("WANDB_MODE", "disabled")
os.environ.setdefault("WANDB_DISABLED", "true")
from ultralytics import YOLO

DATA = r"E:\electical_1\k230_vision\dataset_obb\data.yaml"
PROJ = r"E:\electical_1\k230_vision\runs"

def main():
    epochs = int(sys.argv[1]) if len(sys.argv) > 1 else 120
    imgsz = int(sys.argv[2]) if len(sys.argv) > 2 else 320
    W = r"E:\electical_1\k230_vision\yolo11n-obb.pt"
    model = YOLO(W)
    model.train(
        data=DATA,
        epochs=epochs,
        imgsz=imgsz,
        batch=8,
        amp=False,          # CPU 下不需要 AMP，避免它去检查/联网
        device="cpu",
        workers=0,
        project=PROJ,
        name="black_frame_obb",
        exist_ok=True,
        degrees=15.0,
        fliplr=0.5,
        flipud=0.0,
        mosaic=0.3,
        close_mosaic=15,
        hsv_h=0.015,
        hsv_s=0.5,
        hsv_v=0.4,
        scale=0.5,
        translate=0.1,
        patience=50,
        cache=False,
        plots=True,
        verbose=True,
    )
    print("TRAIN DONE")


if __name__ == "__main__":
    main()

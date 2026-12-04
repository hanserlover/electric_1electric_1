# -*- coding: utf-8 -*-
"""YOLO11-OBB 训练：黑框(01) 检测"""
import os
import sys
from ultralytics import YOLO

DATA = r"E:\electical_1\k230_vision\dataset\data.yaml"
PROJ = r"E:\electical_1\k230_vision\runs"

def main():
    epochs = int(sys.argv[1]) if len(sys.argv) > 1 else 120
    imgsz = int(sys.argv[2]) if len(sys.argv) > 2 else 320
    model = YOLO("yolo11n-obb.pt")
    model.train(
        data=DATA,
        epochs=epochs,
        imgsz=imgsz,
        batch=8,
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

# -*- coding: utf-8 -*-
"""把带 NMS 的 ONNX 转成 kmodel。

输出格式 [1, 300, 7]: cx, cy, w, h, conf, label, angle
"""

import os
import sys
import glob
import numpy as np
import cv2

ONNX = r"E:\electical_1\k230_vision\runs\obb_95img\weights\best.onnx"
KMODEL_OUT = r"E:\electical_1\k230_vision\models\obb_nms_95.kmodel"
CALIB_DIR = r"E:\electical_1\k230_vision\dataset_obb\images\train"
IMGSZ = 320


def letterbox(path, imgsz):
    try:
        img = cv2.imdecode(np.fromfile(path, np.uint8), cv2.IMREAD_COLOR)
    except Exception:
        img = None
    if img is None:
        return None
    h, w = img.shape[:2]
    r = min(imgsz / float(h), imgsz / float(w))
    nw, nh = int(round(w * r)), int(round(h * r))
    canvas = np.full((imgsz, imgsz, 3), 114, np.uint8)
    dx, dy = (imgsz - nw) // 2, (imgsz - nh) // 2
    canvas[dy:dy + nh, dx:dx + nw] = cv2.resize(img, (nw, nh))
    canvas = cv2.cvtColor(canvas, cv2.COLOR_BGR2RGB)
    return canvas.transpose(2, 0, 1)[None].astype(np.float32) / 255.0


def build_calib(count=25):
    files = sorted(glob.glob(os.path.join(CALIB_DIR, "*")))
    datas = []
    for f in files:
        if os.path.splitext(f)[1].lower() not in (".jpg", ".jpeg", ".bmp", ".png"):
            continue
        d = letterbox(f, IMGSZ)
        if d is not None:
            datas.append(d.astype(np.float32))
        if len(datas) >= count:
            break
    while len(datas) < count and datas:
        datas.append(datas[0])
    return np.concatenate(datas, axis=0)


def main():
    import nncase
    print("[NNCASE] loaded")
    print("[NNCASE]", nncase.__file__)

    calib = build_calib(25)
    print("[calib] shape:", calib.shape)

    co = nncase.CompileOptions()
    co.target = "k230"
    co.preprocess = True
    co.swapRB = False
    co.input_shape = [1, 3, IMGSZ, IMGSZ]
    co.input_type = "uint8"
    co.input_layout = "NCHW"
    co.output_layout = "NCHW"
    # 归一化：uint8 0~255 -> float 0~1
    co.mean = [0.0, 0.0, 0.0]
    co.std = [255.0, 255.0, 255.0]
    co.input_range = [0.0, 255.0]

    compiler = nncase.Compiler(co)
    with open(ONNX, "rb") as f:
        compiler.import_onnx(f.read(), nncase.ImportOptions())
    print("[import] onnx ok")

    compiler.quantize(nncase.QuantizeOptions() if False else nncase.QuantizeOptions,
                      calib) if False else None

    # 量化（nncase 2.x 的 API）
    try:
        qo = nncase.QuantizeOptions()
        compiler.quantize(qo, calib)
    except Exception as e:
        print("[quantize] 失败:", e)
        return

    print("[compile] 开始 ...")
    try:
        compiler.compile()
    except Exception as e:
        print("[compile] 失败:", repr(e))
        return

    kmodel = compiler.gencode_tobytes()
    os.makedirs(os.path.dirname(KMODEL_OUT), exist_ok=True)
    with open(KMODEL_OUT, "wb") as f:
        f.write(kmodel)
    print("[KMODEL]", KMODEL_OUT, len(kmodel), "bytes")


if __name__ == "__main__":
    main()

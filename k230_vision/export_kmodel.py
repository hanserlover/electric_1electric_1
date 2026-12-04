# -*- coding: utf-8 -*-
"""
YOLO11-OBB -> ONNX -> kmodel(K230) 转换脚本

用法：
    python export_kmodel.py [--imgsz 320] [--calib 20]

依赖：
    pip install nncase
    Windows 另需从 https://github.com/kendryte/nncase/releases 下载
      nncase_kpu-<与 nncase 同版本>-py2.py3-none-win_amd64.whl 并安装

注意：kmodel 与板端 CanMV 固件里的 nncase runtime 版本需匹配，
      常见对应关系：CanMV K230 v1.2.x -> nncase 2.8.x / 2.9.x
"""
import os
import sys
import glob
import argparse
import numpy as np
import cv2

WEIGHTS = r"E:\electical_1\k230_vision\runs\obb_95img\weights\best.pt"
ONNX_OUT = r"E:\electical_1\k230_vision\runs\obb_95img\weights\best.onnx"   # 带 NMS 的版本
KMODEL_OUT = r"E:\electical_1\k230_vision\models\obb_nms_95.kmodel"
CALIB_DIR = r"E:\electical_1\k230_vision\dataset_obb\images\train"


def export_onnx(imgsz=320):
    from ultralytics import YOLO
    os.makedirs(os.path.dirname(ONNX_OUT), exist_ok=True)
    model = YOLO(WEIGHTS)
    path = model.export(format="onnx", imgsz=imgsz, opset=11,
                        simplify=True, dynamic=False, half=False)
    print("[EXPORT]", path)
    return path


def letterbox(path, imgsz):
    img = cv2.imdecode(np.fromfile(path, np.uint8), cv2.IMREAD_COLOR)
    if img is None:
        return None
    h, w = img.shape[:2]
    r = min(imgsz / h, imgsz / w)
    nw, nh = int(round(w * r)), int(round(h * r))
    resized = cv2.resize(img, (nw, nh))
    canvas = np.zeros((imgsz, imgsz, 3), np.uint8)
    dx, dy = (imgsz - nw) // 2, (imgsz - nh) // 2
    canvas[dy:dy + nh, dx:dx + nw] = resized
    canvas = cv2.cvtColor(canvas, cv2.COLOR_BGR2RGB)
    return canvas.transpose(2, 0, 1)[None].astype(np.uint8)


def generate_calib(imgsz, count):
    files = sorted(glob.glob(os.path.join(CALIB_DIR, "*")))
    files = [f for f in files if os.path.splitext(f)[1].lower()
             in (".jpg", ".jpeg", ".bmp", ".png")]
    datas = []
    for f in files:
        d = letterbox(f, imgsz)
        if d is not None:
            datas.append(d)
        if len(datas) >= count:
            break
    while len(datas) < count and datas:
        datas.append(datas[0])
    return np.concatenate(datas, axis=0)


def compile_kmodel(onnx_path, imgsz=320, calib=20, version_key="auto"):
    import nncase
    print("[NNCASE] loaded:", nncase.__file__)

    compile_options = nncase.CompileOptions()
    compile_options.target = "k230"
    compile_options.preprocess = True
    compile_options.swapRB = False
    compile_options.input_shape = [1, 3, imgsz, imgsz]
    compile_options.input_type = "uint8"
    compile_options.input_layout = "NCHW"
    compile_options.output_layout = "NCHW"
    # 关键：ONNX 模型期望输入是 0~1（float），而 kmodel 输入是 0~255（uint8）。
    # 用 std=255 让 nncase 在模型内部完成 0~255 -> 0~1 的归一化。
    # 之前 std=1.0 表示「原样送入」，数值放大 255 倍，输出全是垃圾
    # （表现为 K230 上满屏假框，而 PC 上用 ultralytics 却完全正常）。
    compile_options.mean = [0.0, 0.0, 0.0]
    compile_options.std = [255.0, 255.0, 255.0]
    compile_options.input_range = [0.0, 255.0]

    compiler = nncase.Compiler(compile_options)
    with open(onnx_path, "rb") as fp:
        model_content = fp.read()
    import_options = nncase.ImportOptions()
    compiler.import_onnx(model_content, import_options)

    # 校准数据形状必须是 (1, 1, 3, H, W)：nncase 内部会再 squeeze 一层，
    # 直接给 (1, 3, H, W) 会报 "need u8[1,3,320,320] but get u8[3,320,320]"
    data = generate_calib(imgsz, calib)
    ptq_options = nncase.PTQTensorOptions()
    ptq_options.samples_count = data.shape[0]
    ptq_options.set_tensor_data([[data[i][None]] for i in range(data.shape[0])])
    compiler.use_ptq(ptq_options)

    compiler.compile()
    kmodel = compiler.gencode_tobytes()
    os.makedirs(os.path.dirname(KMODEL_OUT), exist_ok=True)
    with open(KMODEL_OUT, "wb") as fp:
        fp.write(kmodel)
    print("[KMODEL]", KMODEL_OUT, len(kmodel), "bytes")
    return KMODEL_OUT


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--imgsz", type=int, default=320)
    ap.add_argument("--calib", type=int, default=20)
    ap.add_argument("--skip-onnx", action="store_true")
    ap.add_argument("--skip-kmodel", action="store_true")
    args = ap.parse_args()

    onnx_path = ONNX_OUT if args.skip_onnx else export_onnx(args.imgsz)
    if args.skip_onnx:
        onnx_path = ONNX_OUT
    print("[ONNX]", onnx_path)
    if not args.skip_kmodel:
        compile_kmodel(onnx_path, args.imgsz, args.calib)


if __name__ == "__main__":
    main()

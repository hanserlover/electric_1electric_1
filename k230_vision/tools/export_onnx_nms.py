# -*- coding: utf-8 -*-
"""导出带 NMS 的 ONNX，再用 onnxruntime 验证输出格式。

背景：
  不带 NMS 时输出 [1, 6, 2100]（原始候选），要在 K230 上自己解码网格做 NMS，
  MicroPython 上又慢又容易出错 —— 这正是之前满屏假框的来源。
  带 nms=True 导出后输出变成 [1, 300, 7]：
      x1, y1, x2, y2, conf, label, angle
  已经完成解码和 NMS，K230 端只需读 7 个数。

参考：勘智问答社区「在 k230 上部署运行 obb 模型」讨论
"""

import os
import numpy as np

PT = r"E:\electical_1\k230_vision\runs\obb_95img\weights\best.pt"
OUT_DIR = r"E:\electical_1\k230_vision\models"


def export_nms_onnx():
    from ultralytics import YOLO
    os.environ["YOLO_OFFLINE"] = "1"
    m = YOLO(PT)
    path = m.export(format="onnx", imgsz=320, opset=11, simplify=True,
                    nms=True, dynamic=False, half=False)
    print("[EXPORT]", path)
    return path


def probe(path):
    import onnxruntime as ort
    import cv2
    import glob

    sess = ort.InferenceSession(path, providers=["CPUExecutionProvider"])
    for i in sess.get_inputs():
        print("  输入 %s shape=%s type=%s" % (i.name, i.shape, i.type))
    for o in sess.get_outputs():
        print("  输出 %s shape=%s type=%s" % (o.name, o.shape, o.type))

    imgs = glob.glob(r"E:\electical_1\k230_vision\dataset_obb\images\val\*")
    img_path = None
    for p in imgs:
        if cv2.imread(p) is not None:
            img_path = p
            break
    if img_path is None:
        print("  找不到可读测试图")
        return

    print("  测试图:", os.path.basename(img_path))
    img = cv2.imread(img_path)
    h, w = img.shape[:2]
    SZ = 320
    r = min(SZ / float(h), SZ / float(w))
    nw, nh = int(round(w * r)), int(round(h * r))
    canvas = np.full((SZ, SZ, 3), 114, np.uint8)
    dx, dy = (SZ - nw) // 2, (SZ - nh) // 2
    canvas[dy:dy + nh, dx:dx + nw] = cv2.resize(img, (nw, nh))
    rgb = cv2.cvtColor(canvas, cv2.COLOR_BGR2RGB)
    x = rgb.transpose(2, 0, 1)[None].astype(np.float32) / 255.0

    outs = sess.run(None, {sess.get_inputs()[0].name: x})
    a = np.array(outs[0])
    print("  实际输出 shape=%s" % (a.shape,))

    if a.ndim == 3 and a.shape[2] == 7:
        n = a.shape[1]
        valid = 0
        print("\n  前 8 个框 (x1,y1,x2,y2,conf,label,angle):")
        for i in range(min(n, 8)):
            row = a[0, i]
            conf = row[4]
            flag = "*" if conf > 0.25 else " "
            print("   %s [%7.1f %7.1f %7.1f %7.1f] conf=%.3f cls=%d ang=%.3f"
                  % (flag, row[0], row[1], row[2], row[3], conf, int(row[5]), row[6]))
            if conf > 0.25:
                valid += 1
        print("\n  置信度 > 0.25 的框数: %d" % valid)
    elif a.ndim == 3 and a.shape[1] == 7:
        print("  !! 布局是 [1, 300, 7] 的转置 [1, 7, 300]，需要在 K230 端按列读")
        for i in range(min(8, a.shape[2])):
            row = a[0, :, i]
            print("   [%7.1f %7.1f %7.1f %7.1f] conf=%.3f cls=%d ang=%.3f"
                  % (row[0], row[1], row[2], row[3], row[4], int(row[5]), row[6]))
    else:
        print("  !! 意外的输出形状，需要人工判断")
        flat = a.reshape(-1)
        print("  min=%.3f max=%.3f" % (flat.min(), flat.max()))


if __name__ == "__main__":
    p = export_nms_onnx()
    print("\n=== 验证输出格式 ===")
    probe(p)

# -*- coding: utf-8 -*-
"""诊断 OBB 模型的输入输出格式，确认 K230 端应该怎么喂数据、怎么解码。

关键问题：
  1. 输入是 NCHW 还是 NHWC？
  2. 输出的 2100 个候选里，cx/cy 是「绝对像素坐标」还是「网格相对值」？
  3. 置信度是概率还是 logits？
"""

import os
import numpy as np

ONNX = r"E:\electical_1\k230_vision\runs\obb_95img\weights\best.onnx"
IMG = r"E:\electical_1\k230_vision\dataset_obb\images\val\fk_v_000.jpg"

import onnx
m = onnx.load(ONNX)
print("opset:", [(o.domain, o.version) for o in m.opset_import])

def show(io):
    t = io.type.tensor_type
    dims = []
    for d in t.shape.dim:
        dims.append(d.dim_value if d.dim_value else (d.dim_param or "?"))
    return "%s  shape=%s  dtype=%s" % (io.name, dims, t.elem_type)

print("\n--- 输入 ---")
for i in m.graph.input:
    print(" ", show(i))
print("--- 输出 ---")
for o in m.graph.output:
    print(" ", show(o))

print("\n--- 最后 5 个节点 ---")
for n in list(m.graph.node)[-5:]:
    print(" ", n.op_type, "->", list(n.output))

# ---------- 实际推理 ----------
try:
    import onnxruntime as ort
except ImportError:
    print("\n[跳过推理] onnxruntime 未安装")
    raise SystemExit

import cv2

sess = ort.InferenceSession(ONNX, providers=["CPUExecutionProvider"])
inp = sess.get_inputs()[0]
print("\n实际输入: name=%s shape=%s type=%s" % (inp.name, inp.shape, inp.type))

img = cv2.imread(IMG)
if img is None:
    # 随便找一张
    import glob
    cand = glob.glob(r"E:\electical_1\k230_vision\dataset_obb\images\val\*")
    img = cv2.imread(cand[0]) if cand else None
if img is None:
    print("找不到测试图")
    raise SystemExit

h, w = img.shape[:2]
SZ = 320
r = min(SZ / float(h), SZ / float(w))
nw, nh = int(round(w * r)), int(round(h * r))
canvas = np.full((SZ, SZ, 3), 114, np.uint8)
dx, dy = (SZ - nw) // 2, (SZ - nh) // 2
canvas[dy:dy + nh, dx:dx + nw] = cv2.resize(img, (nw, nh))

rgb = cv2.cvtColor(canvas, cv2.COLOR_BGR2RGB)
x = rgb.transpose(2, 0, 1)[None].astype(np.float32) / 255.0   # NCHW, 归一化
print("喂入: shape=%s  范围 %.2f~%.2f" % (x.shape, x.min(), x.max()))

outs = sess.run(None, {inp.name: x})
print("\n输出数量:", len(outs))
for k, o in enumerate(outs):
    a = np.array(o)
    print("  out[%d] shape=%s dtype=%s" % (k, a.shape, a.dtype))
    flat = a.reshape(-1)
    print("        min=%.3f max=%.3f mean=%.3f" % (flat.min(), flat.max(), flat.mean()))

# 详细看第一个输出的每个通道
a = np.array(outs[0])
if a.ndim == 3:
    ch, n = a.shape[1], a.shape[2]
    print("\n候选数 n=%d, 通道数 ch=%d" % (n, ch))
    for c in range(ch):
        row = a[0, c]
        print("  ch%d: min=%9.3f max=%9.3f  (前5个: %s)" % (
            c, row.min(), row.max(),
            " ".join("%.2f" % v for v in row[:5])))

    # 找置信度最高的候选
    conf = a[0, 4]
    idx = int(np.argmax(conf))
    print("\n最高分候选 i=%d:" % idx)
    names = ["cx", "cy", "w", "h", "conf", "angle"]
    for c in range(min(ch, 6)):
        print("   %-6s = %.4f" % (names[c] if c < len(names) else "ch%d" % c, a[0, c, idx]))

# -*- coding: utf-8 -*-
"""
数据集检查与自动预标注：
  1) fangkuang / xy 两个目录：把已有的 YOLO OBB txt 画回原图，检查标注质量
  2) val 目录：没有标注，用「纸面检测」算法自动预标注，并输出 YOLO OBB txt

输出：
  tools/check_fangkuang.png   20 张标注检查
  tools/check_xy.png          32 张标注检查
  tools/check_val.png         8 张自动检测结果
  val目录/*.txt               自动生成的 YOLO OBB 标注（与图片同名）
"""

import os
import sys
import glob
import math

import cv2
import numpy as np

sys.path.insert(0, r"E:\electical_1\k230_vision\tools")
from auto_annotate import detect_frame, order_quad, quad_area   # noqa: E402

OUT_DIR = r"E:\electical_1\k230_vision\tools"

SETS = {
    "fangkuang": (r"C:\Users\Administrator\Desktop\zhaop\fangkuang\fangkuang", "*.bmp", True),
    "xy":        (r"C:\Users\Administrator\Desktop\zhaop\fangkuang\xy",         "*.jpg", True),
    "val":       (r"C:\Users\Administrator\Desktop\zhaop\val",                  "*.jpg", False),
}


def load_obb_txt(txt_path, w, h):
    """读 YOLO OBB txt -> [(x,y)*4]（像素）"""
    if not os.path.exists(txt_path):
        return None
    raw = open(txt_path).read().strip()
    if not raw:
        return None
    v = raw.split()
    if v[0] != "0" or len(v) != 9:
        return None
    return [((float(v[1 + 2 * i]) * w), (float(v[2 + 2 * i]) * h)) for i in range(4)]


def save_obb_txt(txt_path, pts, w, h):
    """四点 -> YOLO OBB txt（归一化）。

    坐标必须裁剪到 [0,1]：外扩 1.095 倍时靠近画面边缘的框会被推出边界，
    出现负值或 >1 的坐标，训练时会被当成非法样本。
    """
    coords = []
    for p in pts:
        x = min(max(p[0] / float(w), 0.0), 1.0)
        y = min(max(p[1] / float(h), 0.0), 1.0)
        coords.append((x, y))
    line = "0 " + " ".join("%.6f %.6f" % c for c in coords)
    with open(txt_path, "w") as f:
        f.write(line + "\n")


def draw_quad(img, pts, color, thick=3, label=None):
    poly = np.array([[int(round(p[0])), int(round(p[1]))] for p in pts], dtype=np.int32)
    cv2.polylines(img, [poly], True, color, thick)
    for i, p in enumerate(pts):
        cv2.circle(img, (int(p[0]), int(p[1])), 6, color, -1)
    if label:
        cv2.putText(img, label, (int(pts[0][0]) + 8, int(pts[0][1]) - 8),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.7, color, 2)


def process(name, folder, pattern, has_label):
    files = sorted(glob.glob(os.path.join(folder, pattern)))
    if not files:
        print("[%s] 没有图片" % name)
        return

    tiles = []
    stats = {"ok": 0, "fail": 0, "noann": 0}
    lines = []

    for f in files:
        im = cv2.imread(f)
        if im is None:
            continue
        h, w = im.shape[:2]
        base = os.path.splitext(f)[0]

        if has_label:
            pts = load_obb_txt(base + ".txt", w, h)
            if pts is None:
                stats["noann"] += 1
                lines.append("%-14s %dx%d  无/异常标注" % (os.path.basename(f), w, h))
                vis = im.copy()
                cv2.putText(vis, "NO-ANN", (20, 60), cv2.FONT_HERSHEY_SIMPLEX,
                            2.0, (0, 0, 255), 4)
            else:
                stats["ok"] += 1
                vis = im.copy()
                draw_quad(vis, pts, (0, 255, 0), 4, "GT")
                qa = quad_area(pts)
                xs = [p[0] for p in pts]
                ys = [p[1] for p in pts]
                bw = max(xs) - min(xs)
                bh = max(ys) - min(ys)
                lines.append("%-14s %dx%d fill=%.3f asp=%.2f quad=%.3f"
                             % (os.path.basename(f), w, h, qa / (w * h),
                                max(bw, bh) / max(1e-6, min(bw, bh)),
                                qa / (bw * bh) if bw * bh > 0 else 0))
        else:
            pts, diag = detect_frame(im)
            vis = im.copy()
            if pts is None:
                stats["fail"] += 1
                cv2.putText(vis, "FAIL", (20, 60), cv2.FONT_HERSHEY_SIMPLEX,
                            2.0, (0, 0, 255), 4)
                lines.append("%-26s %dx%d  FAIL 未检出" % (os.path.basename(f), w, h))
            else:
                stats["ok"] += 1
                draw_quad(vis, pts, (0, 0, 255), 3, "auto")
                save_obb_txt(base + ".txt", pts, w, h)
                qa = quad_area(pts)
                lines.append("%-26s %dx%d fill=%.3f 已写 txt  | %s"
                             % (os.path.basename(f), w, h, qa / (w * h),
                                diag[0] if diag else ""))

        cv2.putText(vis, os.path.basename(f)[:22], (10, 30),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.8, (0, 255, 255), 2)
        tw = 480
        th = int(h * tw / w)
        vis = cv2.resize(vis, (tw, th))
        tiles.append(vis)

    # 拼图
    if tiles:
        cols = 4 if name != "val" else 4
        th = tiles[0].shape[0]
        tw = tiles[0].shape[1]
        rows = (len(tiles) + cols - 1) // cols
        canvas = np.full((rows * th, cols * tw, 3), 25, dtype=np.uint8)
        for i, t in enumerate(tiles):
            r, c = divmod(i, cols)
            canvas[r * th:(r + 1) * th, c * tw:(c + 1) * tw] = t
        out = os.path.join(OUT_DIR, "check_%s.png" % name)
        cv2.imwrite(out, canvas)
        print("[%s] %d 张 -> %s" % (name, len(tiles), out))

    print("[%s] ok=%d fail=%d noann=%d" % (name, stats["ok"], stats["fail"], stats["noann"]))
    for l in lines:
        print("   ", l)
    print()


def main():
    for name, (folder, pattern, has_label) in SETS.items():
        process(name, folder, pattern, has_label)


if __name__ == "__main__":
    main()

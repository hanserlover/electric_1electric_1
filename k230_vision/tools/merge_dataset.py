# -*- coding: utf-8 -*-
"""
把多个来源的标注合并成一份统一的 YOLO-OBB 训练集。

来源：
  trian/instances.json   COCO 多边形（像素坐标）      35 图
  val/instances.json     COCO 多边形（像素坐标）       8 图
  val/labels_seg/        YOLO OBB（归一化）           与上面同图，二选一
  fangkuang/fangkuang/   YOLO OBB + bmp               20 图
  fangkuang/xy/          YOLO OBB + jpg               32 图

不使用：
  labels (5)/            每行 5 个字段 = YOLO 矩形（cx cy w h），
                         不是四边形，OBB 训练无法使用

输出：
  k230_vision/dataset_obb/
      images/train/*.jpg
      images/val/*.jpg
      labels/train/*.txt
      labels/val/*.txt
      data.yaml
"""

import os
import json
import shutil
import random

ROOT = r"C:\Users\Administrator\Desktop\zhaop"
OUT = r"E:\electical_1\k230_vision\dataset_obb"

SRC_COCO = [
    (os.path.join(ROOT, "trian", "instances.json"), os.path.join(ROOT, "trian"), "trian"),
    (os.path.join(ROOT, "val", "instances.json"), os.path.join(ROOT, "val"), "val"),
]

SRC_YOLO = [
    (os.path.join(ROOT, "fangkuang", "fangkuang"), ("*.bmp",), "fk"),
    (os.path.join(ROOT, "fangkuang", "xy"), ("*.jpg",), "xy"),
]

VAL_RATIO = 0.2
SEED = 42


def ensure_dirs():
    for sub in ("images/train", "images/val", "labels/train", "labels/val"):
        os.makedirs(os.path.join(OUT, sub), exist_ok=True)


def coco_to_obb(json_path, img_dir, tag, items):
    """COCO 多边形 -> (图片路径, 4 点归一化列表)"""
    d = json.load(open(json_path, encoding="utf-8"))
    imgs = {im["id"]: im for im in d["images"]}
    anns = {}
    for a in d["annotations"]:
        anns.setdefault(a["image_id"], []).append(a)

    for img_id, im in sorted(imgs.items()):
        p = os.path.join(img_dir, im["file_name"])
        if not os.path.exists(p):
            print("  缺图:", im["file_name"])
            continue
        w, h = float(im["width"]), float(im["height"])
        quads = []
        for a in anns.get(img_id, []):
            seg = a.get("segmentation")
            if not seg or not seg[0]:
                continue
            poly = seg[0]
            if len(poly) != 8:
                continue
            pts = [(poly[i] / w, poly[i + 1] / h) for i in range(0, 8, 2)]
            pts = [(min(max(x, 0.0), 1.0), min(max(y, 0.0), 1.0)) for x, y in pts]
            quads.append(pts)
        if quads:
            items.append((p, quads, tag))


def yolo_copy(src_dir, patterns, tag, items):
    """已经是 YOLO OBB 的，直接读四点"""
    import glob
    files = []
    for pat in patterns:
        files.extend(glob.glob(os.path.join(src_dir, pat)))
    for p in sorted(files):
        txt = os.path.splitext(p)[0] + ".txt"
        if not os.path.exists(txt):
            continue
        raw = open(txt).read().strip()
        if not raw:
            continue
        quads = []
        for line in raw.splitlines():
            v = line.split()
            if len(v) != 9:
                continue
            pts = [(float(v[1 + 2 * i]), float(v[2 + 2 * i])) for i in range(4)]
            pts = [(min(max(x, 0.0), 1.0), min(max(y, 0.0), 1.0)) for x, y in pts]
            quads.append(pts)
        if quads:
            items.append((p, quads, tag))


def main():
    ensure_dirs()
    items = []

    print("== 读取 COCO 多边形 ==")
    for jp, idir, tag in SRC_COCO:
        if not os.path.exists(jp):
            print("  跳过（不存在）:", jp)
            continue
        before = len(items)
        coco_to_obb(jp, idir, tag, items)
        print("  %-8s +%d 张" % (tag, len(items) - before))

    print("== 读取 YOLO OBB ==")
    for sdir, pats, tag in SRC_YOLO:
        if not os.path.isdir(sdir):
            print("  跳过（不存在）:", sdir)
            continue
        before = len(items)
        yolo_copy(sdir, pats, tag, items)
        print("  %-8s +%d 张" % (tag, len(items) - before))

    print("\n合计 %d 张" % len(items))
    if not items:
        print("没有可用数据")
        return

    random.seed(SEED)
    random.shuffle(items)
    n_val = max(1, int(len(items) * VAL_RATIO))
    splits = {"val": items[:n_val], "train": items[n_val:]}

    for split, arr in splits.items():
        for idx, (src, quads, tag) in enumerate(arr):
            ext = os.path.splitext(src)[1].lower()
            base = "%s_%s_%03d" % (tag, split[0], idx)
            dst_img = os.path.join(OUT, "images", split, base + ext)
            dst_lbl = os.path.join(OUT, "labels", split, base + ".txt")
            shutil.copy2(src, dst_img)
            with open(dst_lbl, "w") as f:
                for q in quads:
                    f.write("0 " + " ".join("%.6f %.6f" % (x, y) for x, y in q) + "\n")

    yaml = """path: %s
train: images/train
val: images/val

names:
  0: frame
""" % OUT.replace("\\", "/")
    with open(os.path.join(OUT, "data.yaml"), "w", encoding="utf-8") as f:
        f.write(yaml)

    print("\n输出目录:", OUT)
    print("  train: %d 张" % len(splits["train"]))
    print("  val  : %d 张" % len(splits["val"]))
    print("  data.yaml 已生成")


if __name__ == "__main__":
    main()

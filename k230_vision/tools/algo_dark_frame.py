# -*- coding: utf-8 -*-
"""
「找画面中唯一的黑框」算法 —— 纯几何，不用模型。

核心洞察：
  靶纸黑框是一个「闭合的空心暗色环」——外面暗、里面亮、且是一个完整回路。
  背景里的椅子腿、桌面边缘、楼梯踏步都是「实心暗块」或「开放折线」，
  没有闭合的内外结构，用拓扑关系就能排除。

算法：
  1. 灰度 + Otsu/自适应阈值 -> 暗区二值图
  2. 形态学闭运算，把胶布连成完整闭环
  3. 用 RETR_CCOMP / RETR_TREE 找轮廓，**只保留有子轮廓的**（= 空心）
  4. 对内轮廓做尺寸/长宽比/位置判据，选唯一那个
  5. 用外轮廓的 minAreaRect / approxPolyDP 得四个角

验证：对 dataset_obb 的 95 张图逐张跑，和真值算 IoU。
"""

import os
import sys
import glob
import json

import cv2
import numpy as np

A4_RATIO = 297.0 / 210.0


def order_quad(pts):
    """P1 左下 / P2 右下 / P3 右上 / P4 左上"""
    cy = sum(p[1] for p in pts) / 4.0
    top = [p for p in pts if p[1] < cy]
    bot = [p for p in pts if p[1] >= cy]
    if len(top) == 2 and len(bot) == 2:
        top = sorted(top, key=lambda p: p[0])
        bot = sorted(bot, key=lambda p: p[0])
        return [bot[0], bot[1], top[1], top[0]]
    pts = sorted(pts, key=lambda p: p[1])
    top = sorted(pts[:2], key=lambda p: p[0])
    bot = sorted(pts[2:], key=lambda p: p[0])
    return [bot[0], bot[1], top[1], top[0]]


def quad_area(pts):
    s = 0.0
    for i in range(4):
        x1, y1 = pts[i]
        x2, y2 = pts[(i + 1) % 4]
        s += x1 * y2 - x2 * y1
    return abs(s) * 0.5


def iou_poly(a, b, w, h):
    """两个四边形的 IoU（栅格近似）"""
    m1 = np.zeros((h, w), np.uint8)
    m2 = np.zeros((h, w), np.uint8)
    cv2.fillPoly(m1, [np.array(a, np.int32)], 255)
    cv2.fillPoly(m2, [np.array(b, np.int32)], 255)
    inter = np.count_nonzero(cv2.bitwise_and(m1, m2))
    union = np.count_nonzero(cv2.bitwise_or(m1, m2))
    return inter / union if union > 0 else 0.0


def find_only_dark_frame(bgr, ret_diag=False):
    """
    返回 (四点, diag) 或 (None, diag)
    四点 = 黑框外角，按 P1左下 P2右下 P3右上 P4左上
    """
    h, w = bgr.shape[:2]
    gray = cv2.cvtColor(bgr, cv2.COLOR_BGR2GRAY)
    total = float(w * h)
    diag = []

    best = None
    best_score = -1.0

    # 黑胶布是连续闭合的，不需要靠膨胀去「补断线」。
    # 反而膨胀会把黑框和背景暗区粘成一片，导致闭环消失。
    # 所以主力用局部自适应阈值（对细结构敏感、跟光照无关），
    # 只在必要时做 1 次极轻的闭运算。
    combos = []
    for bs in (21, 31, 41, 51):
        for cval in (6, 10, 14):
            combos.append(("ada", bs, cval))
    for th in (50, 65, 80, 95, 110):
        combos.append(("fix", th, 0))

    for mode, pa, pb in combos:
        if mode == "ada":
            mask = cv2.adaptiveThreshold(gray, 255,
                                         cv2.ADAPTIVE_THRESH_GAUSSIAN_C,
                                         cv2.THRESH_BINARY_INV, pa, pb)
            ksz, it = 3, 1
        else:
            _, mask = cv2.threshold(gray, pa, 255, cv2.THRESH_BINARY_INV)
            ksz, it = 3, 1

        kernel = cv2.getStructuringElement(cv2.MORPH_RECT, (ksz, ksz))
        mask2 = cv2.morphologyEx(mask, cv2.MORPH_CLOSE, kernel, iterations=it)

        # RETR_CCOMP: 两层，外层边界 + 内层洞
        cnts, hier = cv2.findContours(mask2, cv2.RETR_CCOMP,
                                      cv2.CHAIN_APPROX_SIMPLE)
        if hier is None:
            continue
        hier = hier[0]

        for ci, c in enumerate(cnts):
            # 只处理「有子轮廓」的外轮廓 = 空心
            if hier[ci][3] != -1:      # 有父 = 是内轮廓，跳过
                continue
            child = hier[ci][2]
            if child == -1:            # 没有子 = 实心块，跳过
                continue

            outer_a = cv2.contourArea(c)
            if outer_a < total * 0.008 or outer_a > total * 0.45:
                continue

            # 找最大的子轮廓当「内框」
            inner_best = None
            inner_a_max = 0
            kid = child
            while kid != -1:
                ia = cv2.contourArea(cnts[kid])
                if ia > inner_a_max:
                    inner_a_max = ia
                    inner_best = kid
                kid = hier[kid][0]
            if inner_best is None:
                continue

            # 空心度：内孔面积 / 外轮廓面积，靶纸黑框应该 0.5~0.95
            hollow = inner_a_max / outer_a if outer_a > 0 else 0
            if hollow < 0.30 or hollow > 0.985:
                continue

            # 关键：用 approxPolyDP 得「四边形」，保留梯形/平行四边形。
            # minAreaRect 只能给矩形，纸一倾斜 IoU 就低（实测正是这个原因）。
            peri = cv2.arcLength(c, True)
            quad = None
            for eps in (0.02, 0.03, 0.04, 0.05, 0.06):
                ap = cv2.approxPolyDP(c, eps * peri, True)
                if len(ap) == 4 and cv2.isContourConvex(ap):
                    quad = ap
                    break
            if quad is None:
                continue
            box = quad.reshape(-1, 2)
            bw = max(box[:, 0]) - min(box[:, 0])
            bh = max(box[:, 1]) - min(box[:, 1])
            if bw < 30 or bh < 30:
                continue
            asp = max(bw, bh) / max(1e-6, min(bw, bh))
            # A4 = 1.414。收紧到 1.24~1.58 可排除 16:9 显示器(1.78) 和长条物体。
            if asp < 1.12 or asp > 1.66:
                continue

            fill = outer_a / total
            if fill < 0.006 or fill > 0.45:
                continue

            # 评分：像 A4 + 空心度高 + 面积适中
            s_aspect = 1.0 - abs(asp - A4_RATIO) / A4_RATIO
            s_hollow = 1.0 if 0.6 < hollow < 0.92 else 0.6
            score = s_aspect * 3.0 + s_hollow * 2.0 + min(fill, 0.3) * 3.0

            diag.append("%s(%d,%d) hollow=%.2f asp=%.2f fill=%.3f score=%.2f"
                        % (mode, pa, pb, hollow, asp, fill, score))
            if score > best_score:
                best_score = score
                best = [(float(q[0]), float(q[1])) for q in box]

    if best is None:
        return (None, diag) if ret_diag else None
    return (order_quad(best), diag) if ret_diag else order_quad(best)


def load_gt(dataset_root, img_path):
    """读 YOLO OBB txt 真值"""
    split = os.path.basename(os.path.dirname(img_path))
    base = os.path.splitext(os.path.basename(img_path))[0]
    txt = os.path.join(dataset_root, "labels", split, base + ".txt")
    if not os.path.exists(txt):
        return None
    im = cv2.imread(img_path)
    if im is None:
        return None
    h, w = im.shape[:2]
    quads = []
    for line in open(txt).read().strip().splitlines():
        v = line.split()
        if len(v) != 9:
            continue
        quads.append([(float(v[1 + 2 * i]) * w, float(v[2 + 2 * i]) * h)
                      for i in range(4)])
    return quads


def main():
    root = r"E:\electical_1\k230_vision\dataset_obb"
    imgs = sorted(glob.glob(os.path.join(root, "images", "*", "*")))
    print("共 %d 张图\n" % len(imgs))

    n_ok = 0
    n_fail = 0
    n_gt = 0
    ious = []
    fails = []

    for p in imgs:
        gts = load_gt(root, p)
        if gts is None or not gts:
            continue
        n_gt += 1
        im = cv2.imread(p)
        if im is None:
            continue
        h, w = im.shape[:2]

        pts, diag = find_only_dark_frame(im, ret_diag=True)
        gt = gts[0]

        if pts is None:
            n_fail += 1
            fails.append((os.path.basename(p), "未检出", 0.0))
            continue

        iou = iou_poly(pts, gt, w, h)
        ious.append(iou)
        if iou >= 0.5:
            n_ok += 1
        else:
            n_fail += 1
            fails.append((os.path.basename(p), "IoU低", iou))

    if n_gt == 0:
        print("没有真值")
        return

    import statistics
    print("有真值的图: %d" % n_gt)
    print("IoU>=0.5 (算成功): %d  (%.1f%%)" % (n_ok, 100.0 * n_ok / n_gt))
    print("失败: %d" % n_fail)
    if ious:
        print("IoU 中位数: %.3f  均值: %.3f  最好: %.3f"
              % (statistics.median(ious), sum(ious) / len(ious), max(ious)))
    print("\n失败样例（前 15）:")
    for f in fails[:15]:
        print("   %-22s %-6s IoU=%.3f" % f)


if __name__ == "__main__":
    main()

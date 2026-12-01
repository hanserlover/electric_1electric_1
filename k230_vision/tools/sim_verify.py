# -*- coding: utf-8 -*-
"""
离线仿真验证工具（只在 PC 上跑，不上板）
用 OpenCV 复刻 01_black_frame_roi.py 的处理链，合成一张仿真场景检验：
  1) 粗定位的「够大 + 够方 + 够空心」判据在真实 A4 靶纸上是否成立；
  2) 锁定 ROI 的外扩是否足够；
  3) 「裁切 + 缩放」后的坐标换算与四点排序是否正确；
  4) 精定位四角与原图真值的误差（px / 等效 mm）。

运行：python tools/sim_verify.py
输出：tools/out_sim.png（可视化）+ 控制台数值
"""

import os
import numpy as np
import cv2

# ---------- 与板端一致的参数 ----------
SCENE_W, SCENE_H = 1920, 1080
COARSE_SCALE = 2
BLACK_L_HI = 80
BOX_SIDE_MIN = 40
BLACK_PIXELS_MIN = 300
HOLLOW_MIN = 0.030
HOLLOW_MAX = 0.450
ASPECT_MIN = 0.30
ROI_PAD_RATIO = 0.05
ROI_PAD_MIN = 12
REFINE_MAX_SIDE = 480

HERE = os.path.dirname(os.path.abspath(__file__))
OUT_PNG = os.path.join(HERE, "out_sim.png")


# ============================================================
# 合成仿真场景
# ============================================================
def make_paper_template(mmpix=10, w_mm=210, h_mm=297, border_mm=10):
    """A4 纸模板：白纸 + 10mm 黑胶布边框（贴边）+ 中心十字坐标轴（不触边框）。"""
    W, H = w_mm * mmpix, h_mm * mmpix
    img = np.full((H, W), 238, np.uint8)          # 纸面
    b = border_mm * mmpix
    img[0:b, :] = 22                               # 上
    img[H - b:H, :] = 22                           # 下
    img[:, 0:b] = 22                               # 左
    img[:, W - b:W] = 22                           # 右

    cx, cy = W // 2, H // 2
    t = 2 * mmpix                                   # 轴线宽 2mm
    arm = int(7.5 * 10 * mmpix)                     # 轴长 75mm（不触边框）
    img[cy - t:cy + t, cx - arm:cx + arm] = 55      # 横轴
    img[cy - arm:cy + arm, cx - t:cx + t] = 55      # 纵轴
    tick = int(2.0 * mmpix)
    for k in range(1, 8):                           # 1cm 刻度
        d = k * 10 * mmpix
        img[cy - int(2.5 * mmpix):cy + int(2.5 * mmpix), cx + d:cx + d + tick] = 55
        img[cy - int(2.5 * mmpix):cy + int(2.5 * mmpix), cx - d:cx - d + tick] = 55
        img[cy + d:cy + d + tick, cx - int(2.5 * mmpix):cx + int(2.5 * mmpix)] = 55
        img[cy - d:cy - d + tick, cx - int(2.5 * mmpix):cx + int(2.5 * mmpix)] = 55
    return img


def make_scene():
    """白喷绘布底 + 一条 18mm 黑赛道线（干扰）+ 倾斜放置的 A4 靶纸。"""
    scene = np.full((SCENE_H, SCENE_W), 244, np.uint8)
    cv2.line(scene, (0, 1010), (SCENE_W, 1060), 20, 60)      # 赛道黑线（很粗，易误检）
    cv2.rectangle(scene, (1380, 120), (1880, 620), 205, -1)  # 灰色桌面块（干扰）

    tmpl = make_paper_template()
    th, tw = tmpl.shape
    # 靶纸四角在场景中的落点（带旋转与透视，纸外角 = 黑胶布外角 = 打靶目标点）
    dst = np.float32([[520, 150], [1020, 232], [962, 946], [462, 852]])
    src = np.float32([[0, 0], [tw, 0], [tw, th], [0, th]])
    M = cv2.getPerspectiveTransform(src, dst)

    paper = cv2.warpPerspective(tmpl, M, (SCENE_W, SCENE_H), flags=cv2.INTER_LINEAR)
    mask = cv2.warpPerspective(np.full((th, tw), 255, np.uint8), M,
                               (SCENE_W, SCENE_H), flags=cv2.INTER_NEAREST)
    scene = np.where(mask > 0, paper, scene)
    return scene, dst


# ============================================================
# 复刻板端处理链
# ============================================================
def order_corners(pts):
    pts = [tuple(p) for p in pts]
    cy = sum(p[1] for p in pts) / 4.0
    top = [p for p in pts if p[1] < cy]
    bottom = [p for p in pts if p[1] >= cy]
    if len(top) == 2 and len(bottom) == 2:
        top = sorted(top, key=lambda p: p[0])
        bottom = sorted(bottom, key=lambda p: p[0])
        return [top[0], top[1], bottom[1], bottom[0]]
    ys = sorted(pts, key=lambda p: p[1])
    top = sorted(ys[:2], key=lambda p: p[0])
    bottom = sorted(ys[2:], key=lambda p: p[0])
    return [top[0], top[1], bottom[1], bottom[0]]


def coarse_locate(scene):
    """等价于板端：缩小图上 find_blobs(stride=1) + 空心判别。"""
    small = cv2.resize(scene, (SCENE_W // COARSE_SCALE, SCENE_H // COARSE_SCALE),
                       interpolation=cv2.INTER_AREA)
    black = (small <= BLACK_L_HI).astype(np.uint8)
    n, labels, stats, cents = cv2.connectedComponentsWithStats(black, connectivity=8)
    best, best_area, cand = None, 0, []
    for i in range(1, n):
        x, y, w, h, area = stats[i]
        if w < BOX_SIDE_MIN or h < BOX_SIDE_MIN:
            continue
        if min(w, h) < max(w, h) * ASPECT_MIN:
            continue
        if area < BLACK_PIXELS_MIN:
            continue
        density = area / float(w * h)
        cand.append((x, y, w, h, area, density))
        if density < HOLLOW_MIN or density > HOLLOW_MAX:
            continue
        if w * h > best_area:
            best_area = w * h
            best = (x, y, w, h)
    return best, cand, len(cand)


def refine_quad(scene, roi):
    """等价于板端：ROI 裁切+缩放 -> binary([(80,255)]) -> 暗块外轮廓四边形。"""
    x, y, w, h = roi
    sub = scene[y:y + h, x:x + w]
    long_side = max(w, h)
    scale = 1.0 if long_side <= REFINE_MAX_SIDE else REFINE_MAX_SIDE / float(long_side)
    sw, sh = max(16, int(w * scale)), max(16, int(h * scale))
    sub = cv2.resize(sub, (sw, sh), interpolation=cv2.INTER_LINEAR)

    # binary([(BLACK_L_HI, 255)]): L >= 80 -> 白(255)，其余 -> 黑(0)
    binimg = np.where(sub >= BLACK_L_HI, 255, 0).astype(np.uint8)
    black = (binimg == 0).astype(np.uint8) * 255
    cnts, _ = cv2.findContours(black, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    if not cnts:
        return None
    c = max(cnts, key=cv2.contourArea)
    for eps in (0.02, 0.03, 0.05, 0.08):
        peri = cv2.arcLength(c, True)
        approx = cv2.approxPolyDP(c, eps * peri, True)
        if len(approx) == 4:
            break
    else:
        return None

    inv = w / float(sw)
    pts = [[float(p[0][0]) * inv + x, float(p[0][1]) * inv + y] for p in approx]
    return order_corners(pts)


def main():
    scene, truth = make_scene()
    truth = order_corners([tuple(p) for p in truth])

    box, cand, n_cand = coarse_locate(scene)
    print("=== 粗定位候选（缩小图尺度）===")
    for c in cand:
        print("  x={:4d} y={:4d} w={:3d} h={:3d} area={:6d} density={:.3f}".format(*c))
    if box is None:
        print("!! 粗定位失败")
        return
    print("选中: bbox={}（缩小图）".format(box))

    bx, by, bw, bh = (box[0] * COARSE_SCALE, box[1] * COARSE_SCALE,
                      box[2] * COARSE_SCALE, box[3] * COARSE_SCALE)
    pad_x = max(ROI_PAD_MIN * COARSE_SCALE, int(bw * ROI_PAD_RATIO))
    pad_y = max(ROI_PAD_MIN * COARSE_SCALE, int(bh * ROI_PAD_RATIO))
    roi = (max(0, bx - pad_x), max(0, by - pad_y),
           min(SCENE_W, bw + 2 * pad_x), min(SCENE_H, bh + 2 * pad_y))
    print("锁定 ROI（原图）= {}".format(roi))

    quad = refine_quad(scene, roi)
    print("精定位四角 = {}".format([[int(p[0] + .5), int(p[1] + .5)] for p in quad]))

    # 误差：mm/px 由 A4 长边估计
    paper_len_px = (np.linalg.norm(np.array(truth[1]) - np.array(truth[0])) +
                    np.linalg.norm(np.array(truth[2]) - np.array(truth[1]))) / 2.0
    mm_per_px = 210.0 / paper_len_px
    print("等效 mm/px = {:.3f}".format(mm_per_px))
    print("=== 四点误差（检测 vs 真值，已按左上→右上→右下→左下对齐）===")
    max_err = 0.0
    for i in range(4):
        d = np.linalg.norm(np.array(quad[i]) - np.array(truth[i]))
        max_err = max(max_err, d)
        print("  P{} det=({:7.1f},{:7.1f}) truth=({:7.1f},{:7.1f}) err={:5.2f}px = {:5.2f}mm".format(
            i + 1, quad[i][0], quad[i][1], truth[i][0], truth[i][1], d, d * mm_per_px))
    print("最大误差: {:.2f}px = {:.2f}mm（题判据 D<=10mm）".format(max_err, max_err * mm_per_px))

    # ---------- 可视化 ----------
    vis = cv2.cvtColor(scene, cv2.COLOR_GRAY2BGR)
    cv2.rectangle(vis, (bx, by), (bx + bw, by + bh), (255, 200, 0), 3)
    cv2.rectangle(vis, (roi[0], roi[1]), (roi[0] + roi[2], roi[1] + roi[3]), (255, 0, 255), 2)
    for i in range(4):
        p1 = tuple(np.int32(quad[i]))
        p2 = tuple(np.int32(quad[(i + 1) % 4]))
        cv2.line(vis, p1, p2, (0, 255, 0), 2)
        cv2.circle(vis, p1, 7, (0, 0, 255), -1)
        cv2.putText(vis, "P%d" % (i + 1), (p1[0] + 12, p1[1] - 10),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 0, 255), 2)
    for i in range(4):
        cv2.circle(vis, tuple(np.int32(truth[i])), 10, (0, 255, 255), 2)

    # 放大后的主视图预览（等同板端显示效果）
    big = scene[roi[1]:roi[1] + roi[3], roi[0]:roi[0] + roi[2]]
    ds = min(640.0 / roi[2], 540.0 / roi[3])
    big = cv2.resize(big, (max(16, int(roi[2] * ds)), max(16, int(roi[3] * ds))),
                     interpolation=cv2.INTER_NEAREST)
    big = cv2.cvtColor(big, cv2.COLOR_GRAY2BGR)
    for i in range(4):
        p1 = (int((quad[i][0] - roi[0]) * ds), int((quad[i][1] - roi[1]) * ds))
        p2 = (int((quad[(i + 1) % 4][0] - roi[0]) * ds), int((quad[(i + 1) % 4][1] - roi[1]) * ds))
        cv2.line(big, p1, p2, (0, 255, 0), 2)
        cv2.circle(big, p1, 5, (0, 0, 255), -1)

    canvas = np.zeros((max(vis.shape[0], big.shape[0]),
                       vis.shape[1] + big.shape[1] + 10, 3), np.uint8)
    canvas[0:vis.shape[0], 0:vis.shape[1]] = vis
    canvas[0:big.shape[0], vis.shape[1] + 10:vis.shape[1] + 10 + big.shape[1]] = big
    cv2.putText(canvas, "left: full view  |  right: zoomed ROI", (20, 40),
                cv2.FONT_HERSHEY_SIMPLEX, 1.0, (0, 255, 255), 2)
    cv2.imwrite(OUT_PNG, canvas)
    print("可视化已保存: {}".format(OUT_PNG))


if __name__ == "__main__":
    main()

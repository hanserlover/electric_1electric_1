# -*- coding: utf-8 -*-
"""分析 K230 导出的实时帧，测出激光点的真实 LAB 值，给出精确阈值。

用法：
    python analyze_spot.py <图片路径> [另一个图片...]

它在图上找出「最蓝、最亮」的点，并统计该点的：
    L / A / B 的实测范围
同时对比周边背景（黑框、白纸）的 LAB，看判据窗口应该怎么设。
"""

import sys
import os
import cv2
import numpy as np


def detect_laser_candidates(bgr):
    """找出疑似激光点的区域，返回候选列表"""
    hsv = cv2.cvtColor(bgr, cv2.COLOR_BGR2HSV)
    lab = cv2.cvtColor(bgr, cv2.COLOR_BGR2LAB)   # OpenCV: L 0-255, A/B 0-255(偏置128)
    L = lab[:, :, 0].astype(np.int32)
    A = lab[:, :, 1].astype(np.int32) - 128
    B = lab[:, :, 2].astype(np.int32) - 128
    V = hsv[:, :, 2].astype(np.int32)

    h, w = bgr.shape[:2]
    total = float(h * w)

    # 蓝色判据：B 明显负
    mask = (B < -18) & (L > 90)
    mask_u8 = (mask.astype(np.uint8)) * 255

    kernel = np.ones((3, 3), np.uint8)
    mask_u8 = cv2.morphologyEx(mask_u8, cv2.MORPH_CLOSE, kernel, iterations=1)

    cnts, _ = cv2.findContours(mask_u8, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    cands = []
    for c in cnts:
        area = cv2.contourArea(c)
        px = int(np.count_nonzero(np.zeros((1,), np.uint8)))  # 占位
        x, y, bw, bh = cv2.boundingRect(c)
        n_px = int(cv2.contourArea(c)) if area > 0 else 0
        # 用掩膜内的真实像素数
        sub = mask_u8[y:y + bh, x:x + bw]
        n_px = int(np.count_nonzero(sub))
        if n_px < 1:
            continue
        # 该区域的 LAB 均值 / 极值
        ys, xs = np.where(sub > 0)
        if len(xs) == 0:
            continue
        gy = ys + y
        gx = xs + x
        Ls = L[gy, gx]
        As = A[gy, gx]
        Bs = B[gy, gx]
        cands.append({
            "x": x, "y": y, "w": bw, "h": bh,
            "cx": x + bw * 0.5, "cy": y + bh * 0.5,
            "n": n_px,
            "area_ratio": n_px / total,
            "L": (float(Ls.min()), float(Ls.mean()), float(Ls.max())),
            "A": (float(As.min()), float(As.mean()), float(As.max())),
            "B": (float(Bs.min()), float(Bs.mean()), float(Bs.max())),
            "V": float(V[gy, gx].mean()),
        })
    cands.sort(key=lambda d: -d["B"][1])   # 按 B 的最负值排序（越蓝越前）
    return cands, (L, A, B)


def analyze(path):
    bgr = cv2.imread(path)
    if bgr is None:
        print("读不到:", path)
        return
    h, w = bgr.shape[:2]
    print("\n" + "=" * 70)
    print("图片: %s  (%dx%d)" % (os.path.basename(path), w, h))
    print("=" * 70)

    cands, (L, A, B) = detect_laser_candidates(bgr)
    if not cands:
        print("  没找到任何 B<-18 且 L>90 的候选点")
        print("  说明激光点在这个画面里不明显，或激光没开")
        return

    print("发现 %d 个蓝色候选点，按「最蓝」排序前 6 个：" % len(cands))
    for i, c in enumerate(cands[:6]):
        print("  #%d  pos=(%.0f,%.0f)  size=%dx%d  px=%d  (占画面 %.4f%%)"
              % (i, c["cx"], c["cy"], c["w"], c["h"], c["n"], c["area_ratio"] * 100))
        print("       L: min=%.0f  mean=%.0f  max=%.0f" % c["L"])
        print("       A: min=%.0f  mean=%.0f  max=%.0f" % c["A"])
        print("       B: min=%.0f  mean=%.0f  max=%.0f" % c["B"])

    # 用最蓝的那个点周围采样背景，对比
    best = cands[0]
    print("\n--- 以最蓝候选 (#0) 为中心，取周围环形背景做对比 ---")
    cx, cy = int(best["cx"]), int(best["cy"])
    r_in, r_out = max(best["w"], best["h"]), 40
    ys, xs = np.mgrid[0:h, 0:w]
    d2 = (xs - cx) ** 2 + (ys - cy) ** 2
    ring = (d2 > r_in * r_in) & (d2 < r_out * r_out)
    if ring.sum() > 0:
        Lr = L[ring]
        Ar = A[ring]
        Br = B[ring]
        print("  背景(环形)  L: 均值 %.0f  范围 %.0f~%.0f" % (Lr.mean(), Lr.min(), Lr.max()))
        print("  背景(环形)  A: 均值 %.0f  范围 %.0f~%.0f" % (Ar.mean(), Ar.min(), Ar.max()))
        print("  背景(环形)  B: 均值 %.0f  范围 %.0f~%.0f" % (Br.mean(), Br.min(), Br.max()))
        print("  -> 激光点 B 均值 %.0f，背景 B 均值 %.0f，差值 %.0f"
              % (best["B"][1], Br.mean(), best["B"][1] - Br.mean()))

    # 给出建议阈值
    print("\n--- 建议阈值（覆盖激光点、避开背景）---")
    lmin = max(0, best["L"][0] - 15)
    lmax = min(255, best["L"][2] + 10)
    bmin = min(-1, int(best["B"][0] - 5))
    bmax = int(best["B"][2] + 15)
    print("  SPOT_THRESHOLD = (%d, %d, -50, 30, %d, %d)" % (lmin, lmax, bmin, bmax))
    print("  说明：A 保持宽范围（激光在 A 上不特殊），B 上限取激光点最不负的值再放宽")

    # 存一张可视化
    vis = bgr.copy()
    for c in cands[:3]:
        cv2.rectangle(vis, (c["x"], c["y"]), (c["x"] + c["w"], c["y"] + c["h"]),
                      (0, 0, 255), 2)
        cv2.putText(vis, "B=%.0f L=%.0f" % (c["B"][1], c["L"][1]),
                    (c["x"], max(12, c["y"] - 6)),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0, 255, 255), 1)
    out = os.path.splitext(path)[0] + "_analyzed.jpg"
    cv2.imwrite(out, vis)
    print("\n  可视化已存:", out)


if __name__ == "__main__":
    if len(sys.argv) < 2:
        print("用法: python analyze_spot.py <图片> [图片...]")
        sys.exit(1)
    for p in sys.argv[1:]:
        analyze(p)

# -*- coding: utf-8 -*-
"""
自动预标注：从靶纸图片里检测黑框四边形，导出 COCO segmentation。

用途：先生成一份自动标注，人工在 annotator 里检查微调，比纯手标快得多。

算法（不依赖训练，纯几何）：
  1. 灰度化 + 阈值取暗部（黑胶布是画面里最暗的一类东西）
  2. 形态学闭运算，把胶布连成闭合环
  3. 找外轮廓，取面积最大且像 A4 的那个
  4. approxPolyDP 近似成 4 点多边形
  5. 用「面积/外接矩形比」「长宽比」过滤掉误检

输出：
  instances_auto.json      自动标注（COCO 分割格式，与手标一致）
  auto_vs_manual.png       自动(红) vs 手工(绿) 对比大图
  auto_report.txt          每张的检测结果与判据数值
"""

import os
import sys
import json
import math

import cv2
import numpy as np

BASE = r"C:\Users\Administrator\Desktop\zhaop\trian"
MANUAL_JSON = os.path.join(BASE, "instances.json")
OUT_JSON = os.path.join(BASE, "instances_auto.json")
OUT_VIS = r"E:\electical_1\k230_vision\tools\auto_vs_manual.png"
OUT_TXT = r"E:\electical_1\k230_vision\tools\auto_report.txt"

# A4 长宽比
A4_RATIO = 297.0 / 210.0


def order_quad(pts):
    """排序：P1 左下 P2 右下 P3 右上 P4 左上（与项目约定一致）"""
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


def _ring_dark_ratio(gray, box_pts, shrink=0.12):
    """取四边形内缩一圈的像素带，统计暗像素比例。

    靶纸：纸面外沿紧贴黑胶布 -> 这一圈暗像素很多
    白板/地板反光：全是白的 -> 比例接近 0
    """
    h, w = gray.shape[:2]
    mask = np.zeros((h, w), np.uint8)
    cv2.fillPoly(mask, [np.array(box_pts, dtype=np.int32)], 255)

    pts = np.array(box_pts, dtype=np.float32)
    c = pts.mean(axis=0)
    inner = c + (pts - c) * (1.0 - shrink)
    mask_in = np.zeros((h, w), np.uint8)
    cv2.fillPoly(mask_in, [inner.astype(np.int32)], 255)

    ring = cv2.subtract(mask, mask_in)
    total = int(np.count_nonzero(ring))
    if total <= 0:
        return 0.0
    dark = ((gray < 85) & (ring > 0)).astype(np.uint8)
    return float(np.count_nonzero(dark)) / total


def detect_frame(img_bgr):
    """
    基于「纸面亮块 + 黑框验证」的检测：
      1. 找亮且低饱和的块（纸面候选）
      2. 用边缘暗像素比例验证它外面有没有黑框（区分白板/地板反光）
      3. minAreaRect 近似 -> 外扩 1.095 得黑框四角
    """
    h, w = img_bgr.shape[:2]
    gray = cv2.cvtColor(img_bgr, cv2.COLOR_BGR2GRAY)
    hsv = cv2.cvtColor(img_bgr, cv2.COLOR_BGR2HSV)
    total = float(w * h)

    best = None
    best_score = -1.0
    diag = []

    for v_th in (110, 130, 150, 170):
        mask = ((gray >= v_th) & (hsv[:, :, 1] <= 70)).astype(np.uint8) * 255
        kernel = np.ones((5, 5), np.uint8)
        mask = cv2.morphologyEx(mask, cv2.MORPH_CLOSE, kernel, iterations=2)
        mask = cv2.morphologyEx(mask, cv2.MORPH_OPEN, kernel, iterations=1)

        cnts, _ = cv2.findContours(mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
        for c in cnts:
            ac = cv2.contourArea(c)
            if ac < total * 0.002 or ac > total * 0.45:
                continue

            rect = cv2.minAreaRect(c)
            (rcx, rcy), (rw, rh), rang = rect
            if rw < 15 or rh < 15:
                continue
            box = cv2.boxPoints(rect)
            asp = max(rw, rh) / max(1e-6, min(rw, rh))
            if asp < 1.05 or asp > 1.90:
                continue
            fill = ac / total
            if fill < 0.002 or fill > 0.45:
                continue
            solidity = ac / (rw * rh) if rw * rh > 0 else 0
            if solidity < 0.70:
                continue

            # 关键判据：外沿有没有黑框
            border = _ring_dark_ratio(gray, box)
            if border < 0.10:
                continue

            s_aspect = 1.0 - abs(asp - A4_RATIO) / A4_RATIO
            score = s_aspect * 3.0 + solidity * 1.5 + min(border, 0.6) * 3.0
            diag.append("v=%d fill=%.3f asp=%.2f solid=%.2f border=%.2f score=%.2f"
                        % (v_th, fill, asp, solidity, border, score))
            if score > best_score:
                best_score = score
                best = [(float(q[0]), float(q[1])) for q in box]

    if best is None:
        return None, diag

    pts = order_quad(best)
    cx = sum(p[0] for p in pts) / 4.0
    cy = sum(p[1] for p in pts) / 4.0
    k = 1.095
    pts = [(cx + (p[0] - cx) * k, cy + (p[1] - cy) * k) for p in pts]
    return order_quad(pts), diag


def main():
    if not os.path.exists(MANUAL_JSON):
        print("找不到手工标注:", MANUAL_JSON)
        return

    manual = json.load(open(MANUAL_JSON, encoding="utf-8"))
    imgs = {im["id"]: im for im in manual["images"]}

    manual_ann = {}
    for a in manual["annotations"]:
        manual_ann.setdefault(a["image_id"], []).append(a)

    out_images = []
    out_anns = []
    lines = []
    tiles = []

    ok_cnt = 0
    ann_id = 1

    for img_id in sorted(imgs.keys()):
        im = imgs[img_id]
        path = os.path.join(BASE, im["file_name"])
        if not os.path.exists(path):
            lines.append("id=%-3d %-26s 图片缺失" % (img_id, im["file_name"]))
            continue

        bgr = cv2.imread(path)
        if bgr is None:
            lines.append("id=%-3d %-26s 读图失败" % (img_id, im["file_name"]))
            continue

        pts, diag = detect_frame(bgr)
        h, w = bgr.shape[:2]

        out_images.append({"id": img_id, "file_name": im["file_name"],
                           "width": w, "height": h})

        vis = bgr.copy()
        # 手工标注（绿）
        for a in manual_ann.get(img_id, []):
            seg = a["segmentation"][0]
            mp = np.array([[seg[i], seg[i + 1]] for i in range(0, len(seg), 2)],
                          dtype=np.int32)
            cv2.polylines(vis, [mp], True, (0, 255, 0), 2)

        if pts is not None:
            ok_cnt += 1
            poly = []
            for p in pts:
                poly.extend([round(p[0], 2), round(p[1], 2)])
            qa = quad_area(pts)
            xs = [p[0] for p in pts]
            ys = [p[1] for p in pts]
            x0, y0 = min(xs), min(ys)
            out_anns.append({
                "id": ann_id,
                "image_id": img_id,
                "category_id": 1,
                "bbox": [round(x0, 2), round(y0, 2),
                         round(max(xs) - x0, 2), round(max(ys) - y0, 2)],
                "area": round(qa, 2),
                "iscrowd": 0,
                "segmentation": [poly],
            })
            ann_id += 1

            ap = np.array([[pts[i][0], pts[i][1]] for i in range(4)], dtype=np.int32)
            cv2.polylines(vis, [ap], True, (0, 0, 255), 2)
            for k, p in enumerate(pts):
                cv2.circle(vis, (int(p[0]), int(p[1])), 4, (0, 0, 255), -1)
                cv2.putText(vis, "P%d" % (k + 1), (int(p[0]) + 4, int(p[1]) - 4),
                            cv2.FONT_HERSHEY_SIMPLEX, 0.4, (0, 0, 255), 1)

            lines.append("id=%-3d %-26s OK   fill=%.3f aspect=%.2f  | %s"
                         % (img_id, im["file_name"], qa / (w * h),
                            max(max(xs) - min(xs), max(ys) - min(ys)) /
                            max(1.0, min(max(xs) - min(xs), max(ys) - min(ys))),
                            diag[0] if diag else ""))
        else:
            lines.append("id=%-3d %-26s FAIL 未检出四边形" % (img_id, im["file_name"]))

        cv2.putText(vis, "id%d %s" % (img_id, "OK" if pts else "FAIL"),
                    (4, 16), cv2.FONT_HERSHEY_SIMPLEX, 0.5,
                    (0, 255, 255) if pts else (0, 0, 255), 1)

        tile = cv2.resize(vis, (320, 192))
        tiles.append(tile)

    # 拼图
    cols, rows = 5, 7
    canvas = np.full((rows * 192, cols * 320, 3), 25, dtype=np.uint8)
    for i, t in enumerate(tiles):
        x = (i % cols) * 320
        y = (i // cols) * 192
        canvas[y:y + 192, x:x + 320] = t
    os.makedirs(os.path.dirname(OUT_VIS), exist_ok=True)
    cv2.imwrite(OUT_VIS, canvas)

    # 写 COCO
    coco = {
        "images": out_images,
        "annotations": out_anns,
        "categories": manual["categories"],
        "info": {"description": "auto-labeled by auto_annotate.py"},
    }
    with open(OUT_JSON, "w", encoding="utf-8") as f:
        json.dump(coco, f, ensure_ascii=False, indent=1)

    lines.append("")
    lines.append("检出 %d / %d 张" % (ok_cnt, len(imgs)))
    txt = "\n".join(lines)
    with open(OUT_TXT, "w", encoding="utf-8") as f:
        f.write(txt)
    print(txt)
    print("\n输出:")
    print("  COCO :", OUT_JSON)
    print("  对比 :", OUT_VIS)
    print("  报告 :", OUT_TXT)


if __name__ == "__main__":
    main()

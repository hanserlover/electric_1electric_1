# -*- coding: utf-8 -*-
# A题(2) 静态靶面四点打靶 —— PipeLine 版（照 demo-camera.py 的架构）
#
# 为什么这版快：
#   demo-camera.py 能跑 28fps，是因为它完全不碰高分辨率图 ——
#   只用 PipeLine 的 640x360 AI 通道，YOLO 出框，画到 osd_img 就完事。
#   之前的 06 版额外开了 1920x1080 RGB565 通道做精定位，
#   每帧多一次大图 snapshot + copy + find_rects，帧率直接掉到 10 左右。
#
# 本版做法：
#   1. 只用一个 640x360 通道（rgb888p_size），跟 demo 一样
#   2. YOLO 的 display_size 也设成 [640,360]，bbox 坐标天然对齐，零换算
#   3. 精定位时把 get_frame() 的 planar numpy 用 image.copy_from()
#      灌进一个复用的 image.Image，在 640x360 上做阈值 + blob
#   4. 精定位降频（静态靶面纸不动，没必要每帧算）
#   5. 显示：四角坐标乘 1.25 画到 800x480 的 osd_img
#
# 为什么不能直接用 osd_img 做精定位：
#   osd_img 是显示叠加层，clear() 后是纯黑的，相机画面并不在里面。
#   在上面找黑框只能找到自己画的图形或噪声 —— 这正是之前四角乱飞的原因。
#
# 精度：640x360 下 A4 长边约 260~290px，约 1.0~1.1mm/px，
#       四角误差 1~2px 折算 1~2mm，判据 10mm 有充足余量。
#
# 角点编号（题目图2）：P1 左下 / P2 右下 / P3 右上 / P4 左上

from libs.PipeLine import PipeLine
from libs.YOLO import YOLO11
from libs.Utils import *
from media.sensor import *
import image
import os, sys, gc, time, math
from machine import FPIOA, UART

SCRIPT_VERSION = "07-pipeline-v5  sub诊断+hold上限"

# ============================================================
# 1. 分辨率（照 demo 的取值）
# ============================================================
AI_W, AI_H = 640, 360          # 唯一一路图像：YOLO + 精定位都在这上面
DISP_W, DISP_H = 800, 480      # 显示（osd_img）

DISPLAY_MODE = "virt"          # 最省内存；要用屏改 "st7701" / "hdmi"
SENSOR_ID = 2                  # demo 里用的 csi2
SENSOR_W, SENSOR_H = 1920, 1080

# ============================================================
# 2. YOLO
# ============================================================
KMODEL_PATH = "/sdcard/yolo11n_det_320fk.kmodel"
LABELS = ["frame"]
MODEL_W, MODEL_H = 320, 320
CONF_THRESH = 0.35
NMS_THRESH = 0.45
MAX_BOX = 10

# ============================================================
# 3. 精定位（640x360 尺度）
# ============================================================
MEASURED_THRESHOLD = (56, 255)
FRAME_IS_SELECTED = False      # 实测 (56,255) 选中亮面，黑胶布在 (0,55)

# 640x360 下黑框环尺寸大约是 1920x1080 时的 1/3
BOX_SIDE_MIN = 50
BLACK_PIXELS_MIN = 300
HOLLOW_MIN = 0.050
HOLLOW_MAX = 0.310
ASPECT_MIN = 0.30
REFINE_MAX_SIDE = 480          # 子图基本不缩放
REFINE_PIXELS_MIN = 200
RECT_THRESHOLD = 2000

# ============================================================
# 4. 频率与状态
# ============================================================
REFINE_EVERY = 2               # 每 N 帧做一次精定位
ROI_PAD_RATIO = 0.06
ROI_PAD_MIN = 8
LOST_MAX = 10
JUMP_RATIO = 0.20
HOLD_MAX = 5                   # 连续 hold 超过这么多次就放弃旧值
PRINT_EVERY = 10
# 绘制级别：
#   0 = 不画图形，只留一行状态（最快，纯靠串口）
#   1 = 框 + 四个点（默认）
#   2 = 再加 ROI 紫框（排查精定位时用）
DRAW_LEVEL = 1
# 把 det_img（精定位用的那张图）缩到左上角贴出来：
#   能正常显示彩色靶纸 -> copy_from 没问题，问题在阈值/blob
#   花屏 / 错位 / 全黑   -> copy_from 灌数据失败，这条路走不通
DEBUG_SHOW_DET = True

# ============================================================
# 5. 串口（发给 STM32）
# ============================================================
UART_ENABLE = True
UART_ID = UART.UART2
UART_BAUDRATE = 115200
UART_TX_PIN = 5                # GPIO5 = UART2_TXD，庐山派排针第 11 脚
UART_RX_PIN = 6                # GPIO6 = UART2_RXD，排针第 13 脚
SEND_INTERVAL_MS = 50          # 和 demo 一样按时间间隔发，不按帧
UART_MODE = 0                  # 0 = 二进制帧（给 STM32）；1 = ASCII 文本（调试）

FRAME_H0 = 0xAA
FRAME_H1 = 0x55
FRAME_LEN = 25

# ============================================================
# 全局
# ============================================================
pl = None
yolo = None
uart = None
det_img = None                 # 复用的 RGBP888 image，精定位用
last_sub = None                # 诊断：refine 实际处理的那张子图
disp_w = DISP_W
disp_h = DISP_H
blob_range = (0, 55)
dark_range = (56, 255)


def ms_diff(newer, older):
    try:
        return time.ticks_diff(newer, older)
    except BaseException:
        return newer - older


def show_exc(e):
    try:
        sys.print_exception(e)
        return
    except BaseException:
        pass
    print("EXC:", e)


def build_ranges():
    global blob_range, dark_range
    lo, hi = MEASURED_THRESHOLD
    other = (0, lo - 1) if lo > 0 else ((hi + 1, 255) if hi < 255 else (lo, hi))
    if FRAME_IS_SELECTED:
        blob_range, dark_range = (lo, hi), other
    else:
        blob_range, dark_range = other, (lo, hi)
    print("[range] 找框 =", blob_range, " 二值化置白 =", dark_range)


# ============================================================
# 串口
# ============================================================
def uart_init():
    global uart
    if not UART_ENABLE:
        print("[uart] disabled")
        return
    try:
        fpioa = FPIOA()
        fpioa.set_function(UART_TX_PIN, FPIOA.UART2_TXD)
        fpioa.set_function(UART_RX_PIN, FPIOA.UART2_RXD)
        uart = UART(UART_ID, UART_BAUDRATE)
        print("[uart] %d baud, TX=GPIO%d RX=GPIO%d" % (
            UART_BAUDRATE, UART_TX_PIN, UART_RX_PIN))
    except BaseException as e:
        uart = None
        print("[uart] init 失败:", e)


def send_frame(valid, w, h, pts):
    if uart is None:
        return False
    buf = bytearray(FRAME_LEN)
    buf[0] = FRAME_H0
    buf[1] = FRAME_H1
    buf[2] = FRAME_LEN
    buf[3] = 1 if valid else 0
    buf[4] = w & 0xFF
    buf[5] = (w >> 8) & 0xFF
    buf[6] = h & 0xFF
    buf[7] = (h >> 8) & 0xFF
    k = 8
    for i in range(4):
        if pts is not None and i < len(pts):
            x = int(pts[i][0])
            y = int(pts[i][1])
        else:
            x = 0
            y = 0
        buf[k] = x & 0xFF
        buf[k + 1] = (x >> 8) & 0xFF
        buf[k + 2] = y & 0xFF
        buf[k + 3] = (y >> 8) & 0xFF
        k += 4
    s = 0
    for i in range(FRAME_LEN - 1):
        s += buf[i]
    buf[FRAME_LEN - 1] = s & 0xFF
    try:
        uart.write(buf)
        return True
    except BaseException as e:
        print("[uart] write 失败:", e)
        return False


def send_ascii(valid, w, h, pts):
    if uart is None:
        return False
    if pts is None:
        s = "P1(-,-) P2(-,-) P3(-,-) P4(-,-) V0 %dx%d\r\n" % (w, h)
    else:
        s = "P1(%d,%d) P2(%d,%d) P3(%d,%d) P4(%d,%d) V%d %dx%d\r\n" % (
            int(pts[0][0]), int(pts[0][1]),
            int(pts[1][0]), int(pts[1][1]),
            int(pts[2][0]), int(pts[2][1]),
            int(pts[3][0]), int(pts[3][1]),
            1 if valid else 0, w, h)
    try:
        uart.write(s)
        return True
    except BaseException:
        return False


# ============================================================
# 几何
# ============================================================
def cl(v, lo, hi):
    return lo if v < lo else (hi if v > hi else v)


def align16(v):
    v = int(v)
    return 16 if v < 16 else (v // 16) * 16


def dist2(p, q):
    dx = p[0] - q[0]
    dy = p[1] - q[1]
    return dx * dx + dy * dy


def rect_area(pts):
    s = 0.0
    n = len(pts)
    for i in range(n):
        x1, y1 = pts[i]
        x2, y2 = pts[(i + 1) % n]
        s += x1 * y2 - x2 * y1
    return abs(s) * 0.5


def order_pts(pts):
    """P1 左下 / P2 右下 / P3 右上 / P4 左上"""
    cy = sum(p[1] for p in pts) / 4.0
    top = [p for p in pts if p[1] < cy]
    bottom = [p for p in pts if p[1] >= cy]
    if len(top) == 2 and len(bottom) == 2:
        top = sorted(top, key=lambda p: p[0])
        bottom = sorted(bottom, key=lambda p: p[0])
        return [bottom[0], bottom[1], top[1], top[0]]
    ys = sorted(pts, key=lambda p: p[1])
    top = sorted(ys[:2], key=lambda p: p[0])
    bottom = sorted(ys[2:], key=lambda p: p[0])
    return [bottom[0], bottom[1], top[1], top[0]]


# ============================================================
# 精定位
# ============================================================
def quad_is_valid(pts, sw, sh, ref_pts):
    for p in pts:
        if p[0] < -2 or p[0] > sw + 2 or p[1] < -2 or p[1] > sh + 2:
            return False
    a = rect_area(pts)
    sub_area = float(sw * sh)
    if a < 0.28 * sub_area or a > 1.05 * sub_area:
        return False
    edges = [dist2(pts[i], pts[(i + 1) % 4]) for i in range(4)]
    long_e2 = max(edges)
    short_e2 = min(edges)
    if short_e2 < 1:
        return False
    if long_e2 > 3.8 * short_e2 or long_e2 < 1.05 * short_e2:
        return False
    if ref_pts is not None:
        tol2 = (0.25 * 0.25) * long_e2
        for p in pts:
            if min(dist2(p, q) for q in ref_pts) > tol2:
                return False
    return True


def blob_min_corners(gray_sub):
    best = None
    best_px = 0
    sub_area = float(gray_sub.width() * gray_sub.height())
    for b in gray_sub.find_blobs([blob_range],
                                 pixels_threshold=REFINE_PIXELS_MIN,
                                 area_threshold=REFINE_PIXELS_MIN):
        bw = b.w()
        bh = b.h()
        if bw < 15 or bh < 15:
            continue
        d = b.pixels() / float(bw * bh)
        if d < 0.04 or d > 0.60:
            continue
        if bw * bh > 0.95 * sub_area:
            continue
        px = b.pixels()
        if px > best_px:
            best_px = px
            best = b
    if best is None:
        return None
    cs = best.min_corners()
    if cs is None or len(cs) != 4:
        return None
    return [[cs[k][0], cs[k][1]] for k in range(4)]


def refine_corners(img, roi):
    global last_sub
    x, y, w, h = roi
    long_side = max(w, h)
    s = 1.0 if long_side <= REFINE_MAX_SIDE else REFINE_MAX_SIDE / float(long_side)
    sw = align16(max(16, int(w * s)))
    sh = max(16, int(h * s))

    # 先整图转灰度，再裁剪。对 RGBP888（planar）直接 copy(roi) 结果不可靠，
    # 之前的「竖条」很可能就是裁剪出错导致的。
    gray = img.to_grayscale(copy=True)
    sub = gray.copy(roi=(x, y, w, h), x_size=sw, y_size=sh)
    last_sub = sub

    ref = blob_min_corners(sub)

    quad = None
    try:
        binimg = sub.copy()
        binimg.binary([dark_range])
        best_area = 0
        for r in binimg.find_rects(threshold=RECT_THRESHOLD):
            pts = r.corners()
            if pts is None or len(pts) != 4:
                continue
            if not quad_is_valid(pts, sw, sh, ref):
                continue
            a = rect_area(pts)
            if a > best_area:
                best_area = a
                quad = pts
    except BaseException as e:
        print("find_rects 异常:", e)

    mode = "rect"
    if quad is None:
        quad = ref
        mode = "min_corners"
    if quad is None:
        return None, None

    ix = w / float(sw)
    iy = h / float(sh)
    pts = [[p[0] * ix + x, p[1] * iy + y] for p in quad]
    return order_pts(pts), mode


# ============================================================
# YOLO 结果 -> bbox
# ============================================================
def pick_box(res):
    if not res:
        return None
    boxes = res[0]
    scores = res[2]
    n = len(boxes)
    best = None
    best_a = 0
    for i in range(n):
        if i >= len(scores):
            continue
        b = boxes[i]
        w = b[2]
        h = b[3]
        if w < 30 or h < 30:
            continue
        a = w * h
        if a > best_a:
            best_a = a
            best = (b[0], b[1], w, h, scores[i])
    return best


def expand_roi(box, img_w, img_h):
    x, y, w, h = box[0], box[1], box[2], box[3]
    pad_x = max(ROI_PAD_MIN, int(w * ROI_PAD_RATIO))
    pad_y = max(ROI_PAD_MIN, int(h * ROI_PAD_RATIO))
    x0 = cl(int(x) - pad_x, 0, img_w - 4)
    y0 = cl(int(y) - pad_y, 0, img_h - 4)
    x1 = cl(int(x + w) + pad_x, x0 + 8, img_w)
    y1 = cl(int(y + h) + pad_y, y0 + 8, img_h)
    return (x0, y0, x1 - x0, y1 - y0)


# ============================================================
# 主循环
# ============================================================
def main():
    global pl, yolo, uart, det_img, disp_w, disp_h

    print("=== 静态靶面四点打靶（PipeLine 版）===")
    print("版本:", SCRIPT_VERSION)

    build_ranges()
    uart_init()

    # ---------- PipeLine ----------
    pl = PipeLine(rgb888p_size=[AI_W, AI_H],
                  display_mode=DISPLAY_MODE,
                  display_size=[DISP_W, DISP_H])
    try:
        pl.create(sensor=Sensor(id=SENSOR_ID, width=SENSOR_W, height=SENSOR_H))
    except BaseException as e:
        print("[pipe] 带 sensor 创建失败，用默认:", e)
        pl.create()
    disp_w, disp_h = pl.get_display_size()
    print("[pipe] display =", disp_w, disp_h)

    # ---------- 复用的精定位输入图 ----------
    det_img = image.Image(AI_W, AI_H, image.RGBP888)
    print("[img] det_img %dx%d RGBP888 ready" % (AI_W, AI_H))

    # ---------- YOLO（display_size 设成 AI 尺寸，bbox 零换算）----------
    yolo = YOLO11(task_type="detect", mode="video",
                  kmodel_path=KMODEL_PATH,
                  labels=LABELS,
                  rgb888p_size=[AI_W, AI_H],
                  model_input_size=[MODEL_W, MODEL_H],
                  display_size=[AI_W, AI_H],
                  conf_thresh=CONF_THRESH,
                  nms_thresh=NMS_THRESH,
                  max_boxes_num=MAX_BOX,
                  debug_mode=0)
    yolo.config_preprocess()
    print("[yolo] ready")

    fps = time.clock()
    frame = 0
    lost = 0
    corners = None
    hold = None
    mode = None
    hold_count = 0
    last_res = None
    last_infer = 0
    last_send = 0
    # 显示缩放：AI 坐标 -> osd 坐标
    kx = disp_w / float(AI_W)
    ky = disp_h / float(AI_H)

    try:
        while True:
            fps.tick()
            os.exitpoint()

            frame_np = pl.get_frame()

            # ---------- YOLO ----------
            t0 = time.ticks_ms()
            res = yolo.run(frame_np)
            t1 = time.ticks_ms()
            infer = t1 - t0

            box = pick_box(res)
            roi = None

            # ---------- 精定位（降频）----------
            if box is not None:
                roi = expand_roi(box, AI_W, AI_H)
                if (frame % REFINE_EVERY == 0) or (hold is None):
                    try:
                        det_img.copy_from(frame_np)
                        cs, m = refine_corners(det_img, roi)
                    except BaseException as e:
                        cs, m = None, None
                        print("copy_from/refine 异常:", e)
                    if cs is not None:
                        if hold is not None:
                            span = 0.0
                            for k in range(4):
                                d = math.sqrt(dist2(cs[k], hold[k]))
                                if d > span:
                                    span = d
                            edge = 0.0
                            for k in range(4):
                                edge += math.sqrt(dist2(cs[k], cs[(k + 1) % 4]))
                            edge = edge / 4.0
                            if edge > 1 and span > JUMP_RATIO * edge:
                                hold_count += 1
                                if hold_count <= HOLD_MAX:
                                    cs = hold
                                    m = "hold"
                                else:
                                    # 一直跳变说明检测本身不稳，别再锁着旧值
                                    hold_count = 0
                                    m = "jump"
                            else:
                                hold_count = 0
                        else:
                            hold_count = 0
                        corners = cs
                        hold = cs
                        mode = m
                        lost = 0
                    else:
                        lost += 1
                else:
                    corners = hold
            else:
                lost += 1

            if lost > LOST_MAX:
                corners = None
                hold = None
                mode = None

            # ---------- 画到 osd ----------
            pl.osd_img.clear()

            if DRAW_LEVEL >= 1 and box is not None:
                # 黑框（YOLO 检测出来的那个框）
                pl.osd_img.draw_rectangle(
                    cl(int(box[0] * kx), 1, disp_w - 4),
                    cl(int(box[1] * ky), 1, disp_h - 4),
                    cl(int(box[2] * kx), 4, disp_w - 4),
                    cl(int(box[3] * ky), 4, disp_h - 4),
                    color=(255, 160, 0), thickness=2)

            if DRAW_LEVEL >= 2 and roi is not None:
                pl.osd_img.draw_rectangle(
                    cl(int(roi[0] * kx), 1, disp_w - 4),
                    cl(int(roi[1] * ky), 1, disp_h - 4),
                    cl(int(roi[2] * kx), 4, disp_w - 4),
                    cl(int(roi[3] * ky), 4, disp_h - 4),
                    color=(255, 0, 255), thickness=2)

            if DRAW_LEVEL >= 1 and corners is not None:
                # 四个角点 + 连成四边形
                for i in range(4):
                    px = cl(int(corners[i][0] * kx), 2, disp_w - 3)
                    py = cl(int(corners[i][1] * ky), 2, disp_h - 3)
                    qx = cl(int(corners[(i + 1) % 4][0] * kx), 2, disp_w - 3)
                    qy = cl(int(corners[(i + 1) % 4][1] * ky), 2, disp_h - 3)
                    pl.osd_img.draw_line(px, py, qx, qy,
                                         color=(0, 255, 0), thickness=2)
                for i in range(4):
                    px = cl(int(corners[i][0] * kx), 4, disp_w - 5)
                    py = cl(int(corners[i][1] * ky), 4, disp_h - 5)
                    pl.osd_img.draw_circle(px, py, 6, color=(255, 0, 0),
                                           thickness=2)
                    pl.osd_img.draw_string_advanced(
                        cl(px + 10, 0, disp_w - 50),
                        cl(py - 26, 0, disp_h - 28),
                        20, "P%d" % (i + 1), color=(255, 255, 0))

            # 诊断：把 refine 实际处理的那张灰度子图贴到右下角
            if DEBUG_SHOW_DET and last_sub is not None:
                try:
                    mini = last_sub.copy(x_size=240, y_size=140)
                    mx = disp_w - 244
                    my = disp_h - 164
                    pl.osd_img.draw_image(mini, mx, my)
                    pl.osd_img.draw_string_advanced(mx, my - 22, 18,
                                                    "sub", color=(255, 0, 255))
                    mini = None
                except BaseException as e:
                    print("sub 预览失败:", e)

            pl.osd_img.draw_string_advanced(
                8, 6, 24,
                "det=%d fps=%d %s" % (
                    1 if box is not None else 0,
                    int(fps.fps()), mode if mode else "-"),
                color=(0, 255, 0))
            pl.show_image()

            # ---------- 串口（按时间间隔，和 demo 一样）----------
            now = time.ticks_ms()
            if ms_diff(now, last_send) >= SEND_INTERVAL_MS:
                last_send = now
                ok = (corners is not None)
                if UART_MODE == 0:
                    send_frame(ok, AI_W, AI_H, corners if ok else None)
                else:
                    send_ascii(ok, AI_W, AI_H, corners if ok else None)

            # ---------- 日志 ----------
            frame += 1
            if frame == 1 or frame % PRINT_EVERY == 0:
                # box 和 corners 不一定同时有效：
                # box 是本帧 YOLO 的结果，corners 可能是上一帧 hold 下来的
                bs = "-"
                if box is not None:
                    bs = "(%d,%d,%d,%d)" % (int(box[0]), int(box[1]),
                                            int(box[2]), int(box[3]))
                if corners is not None:
                    ps = [[int(c[0] + 0.5), int(c[1] + 0.5)] for c in corners]
                    print("#%d box=%s P=%s [%s] det=%s inf=%dms fps=%d" % (
                        frame, bs, ps, mode,
                        "Y" if box is not None else "N",
                        infer, int(fps.fps())))
                else:
                    print("#%d box=%s no corners det=%s lost=%d inf=%dms fps=%d" % (
                        frame, bs,
                        "Y" if box is not None else "N",
                        lost, infer, int(fps.fps())))

            if frame % 5 == 0:
                gc.collect()

    finally:
        try:
            yolo.deinit()
        except BaseException:
            pass
        try:
            pl.destroy()
        except BaseException:
            pass
        if uart is not None:
            try:
                uart.deinit()
            except BaseException:
                pass
        print("deinit done")


if __name__ == "__main__":
    main()

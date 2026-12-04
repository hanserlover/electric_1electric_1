# -*- coding: utf-8 -*-
# A题(2) 静态靶面四点打靶 —— 「找画面中唯一的黑框」（纯几何，不用模型）
#
# 思路来源：PC 端 tools/algo_dark_frame.py
#   在 95 张标注数据上实测 83~86% 命中（IoU>=0.5），
#   失败的几乎都是背景里有电脑显示器（也是黑框+亮屏，拓扑与靶纸相同）。
#   实际比赛场地干净，命中率会更高。
#
# 黑胶布是连续闭合的暗色环，所以判断依据是：
#   1. 是一个完整的四边形（find_rects 给的就是四边形，能贴合梯形）
#   2. 长宽比接近 A4（1.414），排除 16:9 显示器(1.78) 和长条物体
#   3. 面积占比合理
#   4. 外沿是暗的、内部是亮的（空心验证）
#
# 输出：34 字节帧（中点 + 激光 + 四角），格式与 01/09 完全一致

import os
import sys
import gc
import time
import math

from media.sensor import *
from media.display import *
from media.media import *
from machine import FPIOA, UART

SCRIPT_VERSION = "10 dark-frame v4 fast"

# ============================================================
# 1. 采集与显示
# ============================================================
DISPLAY_MODE = "LCD"           # LCD=板载屏幕 / VIRT=IDE / HDMI
SENSOR_ID = 2                  # 0=CSI0  1=CSI1  2=CSI2
DET_W, DET_H = 640, 480
TO_IDE = True
SHOW_EVERY = 1

# ============================================================
# 2. 找黑框参数
# ============================================================
RECT_THRESHOLD = 4500          # find_rects 边缘梯度门限；黑胶布是细线，梯度弱，要调小
# 在缩小图上跑 find_rects：640x480 直接跑实测只有 2fps。
# 缩一半后面积少 4 倍，find_rects 快很多，坐标再乘回去即可。
COARSE_SCALE = 3
COARSE_W = 640 // 3
COARSE_H = 480 // 3
FILTER_DIAG = [""]             # 最近一次各候选被过滤的原因
A4_RATIO = 297.0 / 210.0       # 1.414
ASPECT_MIN = 1.12              # 长宽比下限（透视会压缩）
ASPECT_MAX = 1.85              # 上限放宽（透视会让比例变大）；靠空心验证排除干扰
AREA_MIN_RATIO = 0.006         # 占画面面积下限 0.6%
AREA_MAX_RATIO = 0.45          # 上限 45%
# 「空心」验证：框外沿一圈应该是暗的、框内部应该是亮的
RING_DARK_MIN = 0.12           # 外沿暗像素比例下限
INNER_BRIGHT_MIN = 0.55        # 内部亮像素比例下限
DARK_LEVEL = 85                # 灰度低于这个算「暗」
BRIGHT_LEVEL = 110             # 灰度高于这个算「亮」

# ============================================================
# 3. 串口
# ============================================================
UART_ENABLE = True
UART_ID = UART.UART2
UART_BAUDRATE = 115200
UART_TX_PIN = 5
UART_RX_PIN = 6
UART_MODE = 0                  # 0=二进制帧 1=ASCII
SEND_INTERVAL_MS = 50
FRAME_H0 = 0xAA
FRAME_H1 = 0x55
FRAME_LEN = 34

# ============================================================
# 4. 激光光斑
# ============================================================
SPOT_ENABLE = True
SPOT_THRESHOLD = (55, 100, -45, 35, -90, -20)
SPOT_PIXELS_MIN = 3
SPOT_MAX_SIDE = 40

# ============================================================
# 全局
# ============================================================
sensor = None
uart = None
display_w = 800
display_h = 480
LAST_DIAG = ""


def show_exc(e):
    try:
        sys.print_exception(e)
        return
    except BaseException:
        pass
    print("EXC:", e)


def quad_area(pts):
    s = 0.0
    for i in range(4):
        x1, y1 = pts[i]
        x2, y2 = pts[(i + 1) % 4]
        s += x1 * y2 - x2 * y1
    return abs(s) * 0.5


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


# ============================================================
# 串口
# ============================================================
def uart_init():
    global uart
    if not UART_ENABLE:
        return
    try:
        fpioa = FPIOA()
        fpioa.set_function(UART_TX_PIN, FPIOA.UART2_TXD)
        fpioa.set_function(UART_RX_PIN, FPIOA.UART2_RXD)
        uart = UART(UART_ID, UART_BAUDRATE)
        print("[uart] ok")
    except BaseException as e:
        uart = None
        print("[uart] fail:", e)


def send_frame(valid, w, h, pts, spot=None):
    if uart is None:
        return False
    if pts is not None and len(pts) == 4:
        cx = int(sum(q[0] for q in pts) / 4.0 + 0.5)
        cy = int(sum(q[1] for q in pts) / 4.0 + 0.5)
    else:
        cx = w // 2
        cy = h // 2
    if spot is not None:
        lx = int(spot[0] + 0.5)
        ly = int(spot[1] + 0.5)
        sv = 1
    else:
        lx = 0
        ly = 0
        sv = 0

    buf = bytearray(FRAME_LEN)
    buf[0] = FRAME_H0
    buf[1] = FRAME_H1
    buf[2] = FRAME_LEN
    buf[3] = 1 if valid else 0
    buf[4] = w & 0xFF
    buf[5] = (w >> 8) & 0xFF
    buf[6] = h & 0xFF
    buf[7] = (h >> 8) & 0xFF
    buf[8] = cx & 0xFF
    buf[9] = (cx >> 8) & 0xFF
    buf[10] = cy & 0xFF
    buf[11] = (cy >> 8) & 0xFF
    buf[12] = lx & 0xFF
    buf[13] = (lx >> 8) & 0xFF
    buf[14] = ly & 0xFF
    buf[15] = (ly >> 8) & 0xFF
    buf[16] = sv
    k = 17
    for i in range(4):
        if pts is not None and i < len(pts):
            px = int(pts[i][0] + 0.5)
            py = int(pts[i][1] + 0.5)
        else:
            px = 0
            py = 0
        buf[k] = px & 0xFF
        buf[k + 1] = (px >> 8) & 0xFF
        buf[k + 2] = py & 0xFF
        buf[k + 3] = (py >> 8) & 0xFF
        k += 4
    t = 0
    for i in range(FRAME_LEN - 1):
        t += buf[i]
    buf[FRAME_LEN - 1] = t & 0xFF
    try:
        uart.write(buf)
        return True
    except BaseException:
        return False


# ============================================================
# 光斑
# ============================================================
def find_laser_spot(img):
    best = None
    best_px = 0
    try:
        for b in img.find_blobs([SPOT_THRESHOLD],
                                pixels_threshold=SPOT_PIXELS_MIN,
                                area_threshold=SPOT_PIXELS_MIN):
            if b.w() > SPOT_MAX_SIDE or b.h() > SPOT_MAX_SIDE:
                continue
            if b.pixels() > best_px:
                best_px = b.pixels()
                best = b
    except BaseException:
        return None
    if best is None:
        return None
    return (best.cx(), best.cy())


# ============================================================
# 找唯一黑框
# ============================================================
def ring_dark_ratio(gray, pts, gw, gh, shrink=0.14):
    """取四边形内缩一圈的像素带，统计暗像素比例"""
    n = 0
    dark = 0
    # 沿四条边采样
    for i in range(4):
        x1, y1 = pts[i]
        x2, y2 = pts[(i + 1) % 4]
        cx = (x1 + x2) * 0.5
        cy = (y1 + y2) * 0.5
        # 从边中点向中心内缩
        icx = sum(p[0] for p in pts) / 4.0
        icy = sum(p[1] for p in pts) / 4.0
        steps = 12
        for s in range(steps):
            t = s / float(steps) * shrink
            px = int(x1 + (x2 - x1) * (0.15 + 0.7 * s / float(steps)))
            py = int(y1 + (y2 - y1) * (0.15 + 0.7 * s / float(steps)))
            # 向内挪
            px = int(px + (icx - px) * t)
            py = int(py + (icy - py) * t)
            if 0 <= px < gw and 0 <= py < gh:
                n += 1
                if gray.get_pixel(px, py) < DARK_LEVEL:
                    dark += 1
    return dark / float(n) if n > 0 else 0.0


def inner_bright_ratio(gray, pts, gw, gh):
    """框内部（内缩 25%）的亮像素比例"""
    n = 0
    bright = 0
    cx = sum(p[0] for p in pts) / 4.0
    cy = sum(p[1] for p in pts) / 4.0
    # 在内部栅格采样
    for i in range(4):
        for j in range(4):
            u = (i + 0.5) / 4.0
            v = (j + 0.5) / 4.0
            # 双线性插值四边形
            top = (pts[3][0] + (pts[2][0] - pts[3][0]) * u,
                   pts[3][1] + (pts[2][1] - pts[3][1]) * u)
            bot = (pts[0][0] + (pts[1][0] - pts[0][0]) * u,
                   pts[0][1] + (pts[1][1] - pts[0][1]) * u)
            px = int(top[0] + (bot[0] - top[0]) * v)
            py = int(top[1] + (bot[1] - top[1]) * v)
            if 0 <= px < gw and 0 <= py < gh:
                n += 1
                if gray.get_pixel(px, py) > BRIGHT_LEVEL:
                    bright += 1
    return bright / float(n) if n > 0 else 0.0


def find_dark_frame(img):
    """在缩小图上 find_rects，再换算回原图坐标。返回 (四角, 诊断)"""
    global LAST_DIAG
    total_c = float(COARSE_W * COARSE_H)
    best = None
    best_score = -1.0
    reasons = []

    try:
        small = img.copy(x_size=COARSE_W, y_size=COARSE_H)
        gray = small.to_grayscale(copy=True)
    except BaseException as e:
        return None, "prep fail %r" % (e,)

    try:
        rects = small.find_rects(threshold=RECT_THRESHOLD)
    except BaseException as e:
        return None, "rects fail %r" % (e,)

    n_rect = len(rects)
    for r in rects:
        cs = r.corners()
        if len(cs) != 4:
            reasons.append("not4")
            continue
        pts = order_quad([(float(p[0]), float(p[1])) for p in cs])

        area = quad_area(pts)
        fill = area / total_c
        if fill < AREA_MIN_RATIO:
            reasons.append("small%.3f" % fill)
            continue
        if fill > AREA_MAX_RATIO:
            reasons.append("big%.3f" % fill)
            continue

        w1 = math.sqrt((pts[1][0] - pts[0][0]) ** 2 + (pts[1][1] - pts[0][1]) ** 2)
        h1 = math.sqrt((pts[3][0] - pts[0][0]) ** 2 + (pts[3][1] - pts[0][1]) ** 2)
        if w1 < 8 or h1 < 8:
            reasons.append("tiny")
            continue
        asp = max(w1, h1) / max(1e-6, min(w1, h1))
        if asp < ASPECT_MIN or asp > ASPECT_MAX:
            reasons.append("asp%.2f" % asp)
            continue

        rd = ring_dark_ratio(gray, pts, COARSE_W, COARSE_H)
        ib = inner_bright_ratio(gray, pts, COARSE_W, COARSE_H)
        if rd < RING_DARK_MIN:
            reasons.append("dark%.2f" % rd)
            continue
        if ib < INNER_BRIGHT_MIN:
            reasons.append("bri%.2f" % ib)
            continue

        s_asp = 1.0 - abs(asp - A4_RATIO) / A4_RATIO
        score = s_asp * 3.0 + rd * 2.0 + ib + min(fill, 0.25) * 3.0
        reasons.append("OK%.2f" % score)
        if score > best_score:
            best_score = score
            best = pts

    small = None
    gray = None

    if best is None:
        LAST_DIAG = "no-quad(%d)%s" % (n_rect, (":" + ",".join(reasons[:2])) if reasons else "")
        FILTER_DIAG[0] = LAST_DIAG
        return None, LAST_DIAG

    # 缩图坐标 -> 原图坐标
    pts = [(p[0] * COARSE_SCALE, p[1] * COARSE_SCALE) for p in best]
    LAST_DIAG = reasons[-1] if reasons else ""
    FILTER_DIAG[0] = LAST_DIAG
    return order_quad(pts), LAST_DIAG


# ============================================================
# 初始化
# ============================================================
def camera_init():
    global sensor, display_w, display_h
    if DISPLAY_MODE == "LCD":
        display_w, display_h = 800, 480
        Display.init(Display.ST7701, width=display_w, height=display_h, to_ide=TO_IDE)
    elif DISPLAY_MODE == "HDMI":
        display_w, display_h = 1920, 1080
        Display.init(Display.LT9611, width=display_w, height=display_h, to_ide=TO_IDE)
    else:
        display_w, display_h = DET_W, DET_H
        Display.init(Display.VIRT, width=display_w, height=display_h, fps=30, to_ide=TO_IDE)
    print("[cam] display %dx%d" % (display_w, display_h))

    print("[cam] sensor id=%d" % SENSOR_ID)
    sensor = Sensor(id=SENSOR_ID)
    sensor.reset()
    sensor.set_framesize(width=DET_W, height=DET_H, chn=CAM_CHN_ID_0)
    sensor.set_pixformat(Sensor.RGB565, chn=CAM_CHN_ID_0)
    MediaManager.init()
    sensor.run()
    time.sleep_ms(300)
    print("[cam] running")


def camera_deinit():
    try:
        if isinstance(sensor, Sensor):
            sensor.stop()
    except BaseException:
        pass
    try:
        Display.deinit()
    except BaseException:
        pass
    try:
        os.exitpoint(os.EXITPOINT_ENABLE_SLEEP)
        time.sleep_ms(100)
    except BaseException:
        pass
    try:
        MediaManager.deinit()
    except BaseException:
        pass


# ============================================================
# 主循环
# ============================================================
def capture_picture():
    global sensor
    fps = time.clock()
    frame = 0
    last_send = 0

    while True:
        fps.tick()
        try:
            os.exitpoint()
            img = sensor.snapshot(chn=CAM_CHN_ID_0)

            spot = find_laser_spot(img) if SPOT_ENABLE else None
            corners, diag = find_dark_frame(img)

            if frame % SHOW_EVERY == 0:
                if SPOT_ENABLE and spot is not None:
                    img.draw_circle(int(spot[0]), int(spot[1]), 12,
                                    color=(0, 255, 255), thickness=3)
                    img.draw_cross(int(spot[0]), int(spot[1]),
                                   color=(0, 255, 255), size=8, thickness=2)
                if corners is not None:
                    for i in range(4):
                        x1 = int(corners[i][0])
                        y1 = int(corners[i][1])
                        x2 = int(corners[(i + 1) % 4][0])
                        y2 = int(corners[(i + 1) % 4][1])
                        img.draw_line(x1, y1, x2, y2, color=(0, 255, 0), thickness=3)
                    for i in range(4):
                        px = max(2, min(DET_W - 3, int(corners[i][0])))
                        py = max(2, min(DET_H - 3, int(corners[i][1])))
                        img.draw_circle(px, py, 7, color=(255, 0, 0), thickness=2)
                        img.draw_string_advanced(
                            max(0, min(DET_W - 46, px + 9)),
                            max(0, min(DET_H - 28, py - 26)),
                            20, "P%d" % (i + 1), color=(255, 255, 0))
                    ccx = int(sum(q[0] for q in corners) / 4.0)
                    ccy = int(sum(q[1] for q in corners) / 4.0)
                    img.draw_cross(ccx, ccy, color=(255, 0, 255), size=10, thickness=2)
                mcx = DET_W // 2
                mcy = DET_H // 2
                img.draw_circle(mcx, mcy, 22, color=(255, 255, 255), thickness=1)
                img.draw_cross(mcx, mcy, color=(255, 255, 255), size=12, thickness=1)

                img.draw_string_advanced(
                    8, 6, 24,
                    "det=%d fps=%d %s" % (1 if corners is not None else 0,
                                          int(fps.fps()), diag[:20]),
                    color=(0, 255, 0))
                # 版本号常显：确认 IDE 加载的是最新代码（改多次后极易加载旧版）
                img.draw_string_advanced(8, 34, 18, SCRIPT_VERSION[:28],
                                         color=(255, 255, 0))

                sc = min(display_w / float(DET_W), display_h / float(DET_H))
                ow = max(16, int(DET_W * sc)) // 16 * 16
                oh = max(16, int(DET_H * sc))
                if ow == DET_W and oh == DET_H:
                    view = img
                else:
                    view = img.copy(x_size=ow, y_size=oh)
                Display.show_image(view, x=(display_w - ow) // 2,
                                   y=(display_h - oh) // 2)
                view = None

            now = time.ticks_ms()
            if time.ticks_diff(now, last_send) >= SEND_INTERVAL_MS:
                last_send = now
                ok = corners is not None
                send_frame(ok, DET_W, DET_H, corners if ok else None, spot)

            frame += 1
            if frame == 1 or frame % 10 == 0:
                if corners is not None:
                    ps = [[int(c[0] + 0.5), int(c[1] + 0.5)] for c in corners]
                    print("#%d P=%s spot=%s fps=%d | %s" % (
                        frame, ps,
                        ("(%d,%d)" % (spot[0], spot[1])) if spot else "-",
                        int(fps.fps()), diag))
                else:
                    print("#%d det=N spot=%s fps=%d | %s" % (
                        frame,
                        ("(%d,%d)" % (spot[0], spot[1])) if spot else "-",
                        int(fps.fps()), diag))

            img = None
            if frame % 5 == 0:
                gc.collect()

        except KeyboardInterrupt:
            print("user stop")
            break
        except BaseException as e:
            show_exc(e)
            break


def main():
    global uart
    os.exitpoint(os.EXITPOINT_ENABLE)
    cam_ok = False
    try:
        print("=== 找唯一黑框（几何法）===")
        print("版本:", SCRIPT_VERSION)
        uart_init()
        camera_init()
        cam_ok = True
        capture_picture()
    except BaseException as e:
        show_exc(e)
    finally:
        try:
            if uart is not None:
                uart.deinit()
        except BaseException:
            pass
        if cam_ok:
            camera_deinit()
        print("deinit done")


if __name__ == "__main__":
    main()

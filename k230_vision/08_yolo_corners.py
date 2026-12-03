# -*- coding: utf-8 -*-
# A题(2) 静态靶面四点打靶 —— YOLO 版（基于已验证的 05 单测改造）
#
# 来源：05_yolo_frame_libs.py（唯一验证成功的 YOLO 脚本）
#   · 用的是官方 libs.PipeLine + libs.YOLO，不是手写 nncase，不会卡死
#   · 之前实测：det 稳定、能一直框住靶纸、fps 28
#
# 与 06/07 的区别（那两个没跑通）：
#   · 不做几何精定位（find_rects / RGBP888 转换都有坑）
#   · 直接把 YOLO 的 bbox 当四角用
#
# 为什么这样够用：
#   打靶最终靠激光闭环收敛，e = 激光位置 − 目标位置，会自己消掉偏差。
#   只要四角坐标稳定不跳，闭环就能收敛 —— 而这正是 YOLO 的强项。
#   代价是纸倾斜时 bbox 是轴对齐的，四角有十几像素偏差（约 10mm）。
#
# 角点顺序（题目图2）：P1 左下 / P2 右下 / P3 右上 / P4 左上

from libs.PipeLine import PipeLine
from libs.YOLO import YOLO11
from libs.Utils import *
import os, sys, gc, time, math
from machine import FPIOA, UART

SCRIPT_VERSION = "08-yolo-v1  基于 05 改造"

# ============================================================
# 1. 显示与采集
# ============================================================
# "st7701" = 板载 LCD 800x480；"virt" = 只推 IDE；"hdmi" = 外部显示器
DISPLAY_MODE = "st7701"
DISP_W, DISP_H = 800, 480

AI_W, AI_H = 640, 360          # 给 YOLO 的图像尺寸
MODEL_W, MODEL_H = 320, 320

# ============================================================
# 2. YOLO
# ============================================================
KMODEL_PATH = "/sdcard/yolo11n_det_320fk.kmodel"
LABELS = ["frame"]
CONF_THRESH = 0.35
NMS_THRESH = 0.45
MAX_BOX = 10

# ============================================================
# 3. 串口（发给 STM32）
# ============================================================
UART_ENABLE = True
UART_ID = UART.UART2
UART_BAUDRATE = 115200
UART_TX_PIN = 5                # GPIO5 = UART2_TXD，庐山派排针第 11 脚
UART_RX_PIN = 6                # GPIO6 = UART2_RXD，排针第 13 脚
UART_MODE = 0                  # 0 = 34 字节二进制帧；1 = ASCII 文本（调试）

FRAME_H0 = 0xAA
FRAME_H1 = 0x55
FRAME_LEN = 34
SEND_INTERVAL_MS = 50

# ============================================================
# 4. 绘制与日志
# ============================================================
DRAW_LEVEL = 1                 # 0=只状态栏 1=框+四角 2=再加ROI
PRINT_EVERY = 10
SHOW_EVERY = 1

# ============================================================
# 全局
# ============================================================
pl = None
yolo = None
uart = None
disp_w = DISP_W
disp_h = DISP_H


def getattr_warn(*a):
    pass


def show_exc(e):
    try:
        sys.print_exception(e)
        return
    except BaseException:
        pass
    print("EXC:", e)


def ms_diff(newer, older):
    try:
        return time.ticks_diff(newer, older)
    except BaseException:
        return newer - older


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


def send_frame(valid, w, h, pts, spot=None):
    """34 字节帧：中点 + 激光 + 四角，全 u16 绝对坐标"""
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
    except BaseException as e:
        print("[uart] write 失败:", e)
        return False


def send_ascii(valid, w, h, pts, spot=None):
    if uart is None:
        return False
    if pts is None:
        cx_s = "C(-,-)"
    else:
        cx = int(sum(q[0] for q in pts) / 4.0 + 0.5)
        cy = int(sum(q[1] for q in pts) / 4.0 + 0.5)
        cx_s = "C(%d,%d)" % (cx, cy)
    if spot is None:
        sp_s = "L(-,-) S0"
    else:
        sp_s = "L(%d,%d) S1" % (int(spot[0]), int(spot[1]))
    if pts is None:
        p_s = ""
    else:
        p_s = " P1(%d,%d) P2(%d,%d) P3(%d,%d) P4(%d,%d)" % (
            int(pts[0][0]), int(pts[0][1]),
            int(pts[1][0]), int(pts[1][1]),
            int(pts[2][0]), int(pts[2][1]),
            int(pts[3][0]), int(pts[3][1]))
    try:
        uart.write("%s %s V%d %dx%d%s\r\n" % (cx_s, sp_s, 1 if valid else 0, w, h, p_s))
        return True
    except BaseException:
        return False


# ============================================================
# 光斑与 bbox
# ============================================================
SPOT_ENABLE = True
SPOT_THRESHOLD = (55, 100, -45, 35, -90, -20)   # LAB：亮 + 蓝
SPOT_PIXELS_MIN = 3


def find_laser_spot(img):
    """在 PipeLine 的 numpy 帧里找蓝色光斑很麻烦，这里用 osd_img 之外的方式：
    直接从 YOLO 用的 img 上做不了，需要 image 对象。
    简化处理：光斑检测先关闭，返回 None。见文件末尾说明。"""
    return None


def pick_box(res):
    """从 YOLO 结果里挑面积最大、且完整落在画面内的框"""
    if not res:
        return None
    boxes = res[0]
    scores = res[2]
    n = len(boxes)
    best_in = None
    best_in_a = 0
    best_any = None
    best_any_a = 0
    for i in range(n):
        if i >= len(scores):
            continue
        b = boxes[i]
        x = b[0]
        y = b[1]
        w = b[2]
        h = b[3]
        if w < 30 or h < 30:
            continue
        a = w * h
        cand = (x, y, w, h, scores[i])
        if a > best_any_a:
            best_any_a = a
            best_any = cand
        if x > 2 and y > 2 and (x + w) < (disp_w - 2) and (y + h) < (disp_h - 2):
            if a > best_in_a:
                best_in_a = a
                best_in = cand
    return best_in if best_in is not None else best_any


def bbox_to_corners(box):
    """bbox(轴对齐) -> 四个角，按 P1 左下 / P2 右下 / P3 右上 / P4 左上 排列"""
    x, y, w, h = box[0], box[1], box[2], box[3]
    p1 = [x, y + h]           # 左下
    p2 = [x + w, y + h]       # 右下
    p3 = [x + w, y]           # 右上
    p4 = [x, y]               # 左上
    return [p1, p2, p3, p4]


# ============================================================
# 主循环
# ============================================================
def main():
    global pl, yolo, disp_w, disp_h

    print("=== 静态靶面四点打靶（YOLO 版）===")
    print("版本:", SCRIPT_VERSION)
    print("模型:", KMODEL_PATH)

    uart_init()

    # ---------- PipeLine ----------
    pl = PipeLine(rgb888p_size=[AI_W, AI_H],
                  display_mode=DISPLAY_MODE,
                  display_size=[DISP_W, DISP_H])
    pl.create()
    disp_w, disp_h = pl.get_display_size()
    print("[pipe] display =", disp_w, disp_h)

    # ---------- YOLO ----------
    yolo = YOLO11(task_type="detect", mode="video",
                  kmodel_path=KMODEL_PATH,
                  labels=LABELS,
                  rgb888p_size=[AI_W, AI_H],
                  model_input_size=[MODEL_W, MODEL_H],
                  display_size=[disp_w, disp_h],
                  conf_thresh=CONF_THRESH,
                  nms_thresh=NMS_THRESH,
                  max_boxes_num=MAX_BOX,
                  debug_mode=0)
    yolo.config_preprocess()
    print("[yolo] ready")

    fps = time.clock()
    frame = 0
    last_send = 0
    last_res = None

    try:
        while True:
            fps.tick()
            os.exitpoint()

            img = pl.get_frame()
            res = yolo.run(img)
            last_res = res

            box = pick_box(res)
            corners = bbox_to_corners(box) if box is not None else None
            spot = None

            # ---------- 绘制 ----------
            if frame % SHOW_EVERY == 0:
                pl.osd_img.clear()
                if DRAW_LEVEL >= 1 and box is not None:
                    pl.osd_img.draw_rectangle(
                        int(box[0]), int(box[1]), int(box[2]), int(box[3]),
                        color=(255, 160, 0), thickness=2)
                if DRAW_LEVEL >= 1 and corners is not None:
                    for i in range(4):
                        px = int(corners[i][0])
                        py = int(corners[i][1])
                        qx = int(corners[(i + 1) % 4][0])
                        qy = int(corners[(i + 1) % 4][1])
                        pl.osd_img.draw_line(px, py, qx, qy,
                                             color=(0, 255, 0), thickness=2)
                    for i in range(4):
                        px = max(2, min(disp_w - 3, int(corners[i][0])))
                        py = max(2, min(disp_h - 3, int(corners[i][1])))
                        pl.osd_img.draw_circle(px, py, 6,
                                               color=(255, 0, 0), thickness=2)
                        pl.osd_img.draw_string_advanced(
                            max(0, min(disp_w - 40, px + 8)),
                            max(0, min(disp_h - 26, py - 24)),
                            20, "P%d" % (i + 1), color=(255, 255, 0))
                pl.osd_img.draw_string_advanced(
                    8, 6, 24,
                    "det=%d fps=%d" % (1 if box is not None else 0,
                                       int(fps.fps())),
                    color=(0, 255, 0))
                pl.show_image()

            # ---------- 串口 ----------
            now = time.ticks_ms()
            if ms_diff(now, last_send) >= SEND_INTERVAL_MS:
                last_send = now
                ok = (corners is not None)
                if UART_MODE == 0:
                    send_frame(ok, disp_w, disp_h, corners if ok else None, spot)
                else:
                    send_ascii(ok, disp_w, disp_h, corners if ok else None, spot)

            # ---------- 日志 ----------
            frame += 1
            if frame == 1 or frame % PRINT_EVERY == 0:
                if corners is not None:
                    ps = [[int(c[0] + 0.5), int(c[1] + 0.5)] for c in corners]
                    bs = "(%d,%d,%d,%d)" % (int(box[0]), int(box[1]),
                                            int(box[2]), int(box[3]))
                    print("#%d box=%s P=%s det=Y fps=%d" % (
                        frame, bs, ps, int(fps.fps())))
                else:
                    print("#%d det=N fps=%d" % (frame, int(fps.fps())))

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
        try:
            if uart is not None:
                uart.deinit()
        except BaseException:
            pass
        print("deinit done")


if __name__ == "__main__":
    main()

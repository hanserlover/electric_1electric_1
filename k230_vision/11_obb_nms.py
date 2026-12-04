# -*- coding: utf-8 -*-
# A题(2) 静态靶面四点打靶 —— OBB 模型 + 模型内 NMS
#
# 关键改进（相对 10_dark_frame / k230_obb_infer 的旧版本）：
#   导出 ONNX 时开启 nms=True，模型输出从 [1, 6, 2100] 变成 [1, 300, 7]。
#   300 个框是已经做完解码和 NMS 的结果，每行 7 个数：
#       cx, cy, w, h, conf, label, angle
#   所以 K230 端不需要自己解码网格、不需要自己做旋转 NMS —— 只读 7 个数。
#
#   旧做法在 MicroPython 上跑 2100 个候选的解码 + O(n^2) NMS，
#   既慢（实测 3~7fps）又容易出系统性错误（满屏固定位置假框）。
#
# kmodel 输入归一化：编译时 std=255，把 uint8 0~255 归一化到 0~1，
# 与 ONNX 训练时的 /255 一致。缺了这步会导致"PC 上正常、板子上全乱"。
#
# 模型：/sdcard/obb_nms_95.kmodel   （12.2MB，2026-12-05 生成）
# 输出：34 字节帧（中点 + 激光 + 四角），格式与 01/09 一致

import os
import sys
import gc
import time
import math

import image
import nncase_runtime as nn
import ulab.numpy as np

from media.sensor import *
from media.display import *
from media.media import *
from machine import FPIOA, UART

SCRIPT_VERSION = "11 obb-nms v2 dbg"

# ============================================================
# 1. 采集与显示
# ============================================================
DISPLAY_MODE = "LCD"           # LCD / VIRT / HDMI
SENSOR_ID = 2                  # 0=CSI0  1=CSI1  2=CSI2
DET_W, DET_H = 640, 480
TO_IDE = True
SHOW_EVERY = 1

# ============================================================
# 2. 模型
# ============================================================
KMODEL_PATH = "/sdcard/obb_nms_95.kmodel"
MODEL_SIZE = 320
MAX_BOXES = 300
CONF_TH = 0.30                 # 模型输出已是 0~1 概率
DRAW_TOP = 3                   # 最多画前 N 个框

# ============================================================
# 3. 激光光斑
# ============================================================
SPOT_ENABLE = True
SPOT_THRESHOLD = (55, 100, -45, 35, -90, -20)
SPOT_PIXELS_MIN = 3
SPOT_MAX_SIDE = 40

# ============================================================
# 4. 串口
# ============================================================
UART_ENABLE = True
UART_ID = UART.UART2
UART_BAUDRATE = 115200
UART_TX_PIN = 5
UART_RX_PIN = 6
SEND_INTERVAL_MS = 50
FRAME_H0 = 0xAA
FRAME_H1 = 0x55
FRAME_LEN = 34

# ============================================================
# 全局
# ============================================================
sensor = None
kpu = None
uart = None
display_w = 800
display_h = 480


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


def rbox_to_points(cx, cy, w, h, ang):
    """旋转框 (cx,cy,w,h,angle) -> 四个角点"""
    ca = math.cos(ang)
    sa = math.sin(ang)
    hw = w * 0.5
    hh = h * 0.5
    dx0 = ca * hw
    dx1 = -sa * hh
    dy0 = sa * hw
    dy1 = ca * hh
    return [
        (cx - dx0 - dx1, cy - dy0 - dy1),
        (cx + dx0 - dx1, cy + dy0 - dy1),
        (cx + dx0 + dx1, cy + dy0 + dy1),
        (cx - dx0 + dx1, cy - dy0 + dy1),
    ]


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
# 模型
# ============================================================
def letterbox_to_tensor(img):
    """把相机图 letterbox 到 320x320，转成 NCHW uint8 tensor

    返回 (tensor, ratio, pad_x, pad_y)
    """
    w, h = img.width(), img.height()
    r = min(MODEL_SIZE / float(h), MODEL_SIZE / float(w))
    nw = int(round(w * r))
    nh = int(round(h * r))
    px = (MODEL_SIZE - nw) // 2
    py = (MODEL_SIZE - nh) // 2

    # RGBP888 = planar(RRR…GGG…BBB…)，内存顺序天生是 CHW
    dst = image.Image(MODEL_SIZE, MODEL_SIZE, image.RGBP888)
    try:
        dst.draw_rectangle(0, 0, MODEL_SIZE, MODEL_SIZE,
                           color=(114, 114, 114), fill=True)
    except BaseException:
        pass
    dst.draw_image(img, px, py, x_scale=r, y_scale=r)
    buf = dst.bytearray()
    tensor = nn.from_numpy(
        np.frombuffer(buf, dtype=np.uint8).reshape((1, 3, MODEL_SIZE, MODEL_SIZE)))
    return tensor, r, px, py


def decode_nms(outs, r, px, py):
    """[1, 300, 7] -> [(四角, conf), ...]

    因为 NMS 已在模型内完成，这里只做：读 7 个数、反 letterbox、转四角。
    """
    dets = []
    try:
        arr = outs[0].tolist()
    except BaseException:
        try:
            arr = np.array(outs[0]).tolist()
        except BaseException:
            return dets

    rows = arr[0] if (len(arr) == 1 and isinstance(arr[0], (list, tuple))) else arr
    n = len(rows)
    for i in range(n):
        row = rows[i]
        if len(row) < 7:
            continue
        conf = float(row[4])
        if conf < CONF_TH:
            continue
        cx = float(row[0])
        cy = float(row[1])
        bw = float(row[2])
        bh = float(row[3])
        ang = float(row[6])
        # letterbox 反算回原图坐标
        cx = (cx - px) / r
        cy = (cy - py) / r
        bw = bw / r
        bh = bh / r
        pts = order_quad(rbox_to_points(cx, cy, bw, bh, ang))
        dets.append((pts, conf))
    return dets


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
    print("[cam] configured")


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
    fps = time.clock()
    frame = 0
    last_send = 0
    last_dets = []

    while True:
        fps.tick()
        try:
            os.exitpoint()
            img = sensor.snapshot(chn=CAM_CHN_ID_0)

            spot = find_laser_spot(img) if SPOT_ENABLE else None

            # ---------- 推理 ----------
            t_inf = time.ticks_ms()
            tensor, r, px, py = letterbox_to_tensor(img)
            kpu.set_input_tensor(0, tensor)
            kpu.run()
            outs = []
            for i in range(kpu.outputs_size()):
                o = kpu.get_output_tensor(i)
                outs.append(o.to_numpy() if hasattr(o, "to_numpy") else o)
            infer_ms = time.ticks_ms() - t_inf

            if frame <= 2:
                print("[dbg] infer %d ms, outs=%d shape=%s" % (
                    infer_ms, len(outs),
                    [getattr(o, "shape", "?") for o in outs]))
                try:
                    _a = outs[0].tolist()
                    _rows = _a[0] if (len(_a) == 1 and isinstance(_a[0], (list, tuple))) else _a
                    print("[dbg] rows=%d rowlen=%d" % (len(_rows), len(_rows[0])))
                    for _i in range(5):
                        _r = _rows[_i]
                        print("[dbg] #%d %s" % (
                            _i, " ".join("%.3f" % float(v) for v in _r)))
                except BaseException as _e:
                    print("[dbg] dump fail:", _e)

            dets = decode_nms(outs, r, px, py)
            if dets:
                dets.sort(key=lambda x: -x[1])
                last_dets = dets

            best = dets[0] if dets else None
            corners = best[0] if best is not None else None

            # ---------- 绘制 ----------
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
                        qx = max(2, min(DET_W - 3, int(corners[i][0])))
                        qy = max(2, min(DET_H - 3, int(corners[i][1])))
                        img.draw_circle(qx, qy, 7, color=(255, 0, 0), thickness=2)
                        img.draw_string_advanced(
                            max(0, min(DET_W - 46, qx + 9)),
                            max(0, min(DET_H - 28, qy - 26)),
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
                    "det=%d conf=%.2f fps=%d" % (
                        len(dets), best[1] if best else 0.0, int(fps.fps())),
                    color=(0, 255, 0))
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

            # ---------- 串口 ----------
            now = time.ticks_ms()
            if time.ticks_diff(now, last_send) >= SEND_INTERVAL_MS:
                last_send = now
                send_frame(corners is not None, DET_W, DET_H, corners, spot)

            frame += 1
            if frame == 1 or frame % 10 == 0:
                if corners is not None:
                    ps = [[int(c[0] + 0.5), int(c[1] + 0.5)] for c in corners]
                    print("#%d n=%d conf=%.2f P=%s spot=%s fps=%d" % (
                        frame, len(dets), best[1], ps,
                        ("(%d,%d)" % (spot[0], spot[1])) if spot else "-",
                        int(fps.fps())))
                else:
                    print("#%d det=N spot=%s fps=%d" % (
                        frame,
                        ("(%d,%d)" % (spot[0], spot[1])) if spot else "-",
                        int(fps.fps())))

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
    global kpu
    os.exitpoint(os.EXITPOINT_ENABLE)
    cam_ok = False
    try:
        print("=== OBB 模型 + 模型内 NMS ===")
        print("版本:", SCRIPT_VERSION)
        print("模型:", KMODEL_PATH)

        uart_init()
        camera_init()
        cam_ok = True

        # KPU 必须在 sensor.run 之前加载（media buffer 会抢内存）
        print("[kpu] load_kmodel ...")
        kpu = nn.kpu()
        kpu.load_kmodel(KMODEL_PATH)
        print("[kpu] loaded")

        print("[cam] sensor.run ...")
        sensor.run()
        time.sleep_ms(300)
        print("[cam] running")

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

# -*- coding: utf-8 -*-
# A题(2) 静态靶面四点打靶 —— 主程序（YOLO 粗定位 + 几何精定位）
#
# 任务：识别黑胶布边框的四个角点 P1~P4，通过串口发给 STM32F103RCT6
#
# 架构（关键，别改）：
#   CHN0 1920x1080 RGB565  -> 精定位 + 显示（相机真图，不是显示层）
#   CHN1  640x360 RGBP888  -> 喂 YOLO（planar 格式，libs 要这个）
#
#   YOLO 检测 bbox（display_size 设为 CHN0 尺寸，所以 bbox 直接在 CHN0 坐标系）
#     -> 外扩成 ROI
#     -> 在 CHN0 的相机图上做阈值 + blob 精定位四个角
#     -> 串口发 25 字节帧
#
# 为什么必须两级：
#   det 模型只输出轴对齐矩形，纸旋转 5° 时 bbox 角偏离真实角 ~25mm，
#   而判据只要 10mm。YOLO 只回答"纸在哪"，四角交给几何方法。
#
# 上一版（v1）把 pl.osd_img 当相机图用是错的：
#   osd_img 是显示叠加层，clear() 后是黑的，相机画面并不在里面，
#   所以在上面找黑框只能找到残留图形 —— 四角会飘到画面别处。
#
# 角点编号（题目图2）：P1 左下 / P2 右下 / P3 右上 / P4 左上

import os, sys, gc, time, math

from media.sensor import *
from media.display import *
from media.media import *
from machine import FPIOA, UART
from libs.YOLO import YOLO11
from libs.Utils import *

SCRIPT_VERSION = "06-v15 rect直采+YOLO隔帧"

# ============================================================
# 1. 显示与采集
# ============================================================
DISPLAY_MODE = "VIRT"          # VIRT 最省内存；HDMI / LCD 也可

# ============================================================
# 性能档位：降分辨率是提 fps 最有效的手段
#   PERF_MODE 0 = 1920x1080（太重，find_blobs 慢，fps 只有 10 左右，不推荐）
#              1 = 1280x720  <- 默认。黑框(10mm)约 12px 宽，find_rects 够用，fps 18~22
#              2 = 960x540   黑框约 9px，fps 24~28，find_rects 勉强
# 打靶判据 D<=10mm：1280x720 下约 0.75mm/px，10mm 对应 13px，余量充足
# ============================================================
PERF_MODE = 1

if PERF_MODE == 0:
    DET_W, DET_H = 1920, 1080          # CHN0：精定位 + 显示
    AI_W, AI_H = 640, 360              # CHN1：给 YOLO
    DISP_W, DISP_H = 800, 480          # 显示
    YOLO_EVERY = 1                     # 每 N 帧跑一次 YOLO
    REFINE_EVERY = 1                   # 每 N 帧做一次精定位
elif PERF_MODE == 1:
    DET_W, DET_H = 1280, 720
    AI_W, AI_H = 640, 360
    DISP_W, DISP_H = 800, 480
    YOLO_EVERY = 2                     # 隔帧检测：纸不动，没必要每帧跑 28ms
    REFINE_EVERY = 2
else:
    DET_W, DET_H = 960, 540
    AI_W, AI_H = 480, 272
    DISP_W, DISP_H = 640, 360
    YOLO_EVERY = 2
    REFINE_EVERY = 2

# 静态靶面：四角只在「还没算过 / 隔太久 / 框明显移动」时重算，其余帧直接复用。
# 打靶时纸和车都不动，四角就是常数 —— 没必要每帧重算，这样精度和帧率能兼得。
REFINE_INTERVAL = 30           # 已有 rect 时的复查间隔（帧）
REFINE_RETRY = 3               # 还是 min_corners 时的重试间隔（帧），别每帧都试
BOX_MOVE_RATIO = 0.10          # 框相对上次变化超过这个比例就重算
BOX_HOLD_MAX = 30              # YOLO 连续丢失这么多帧后才真的放弃（静态场景纸没动）

# ============================================================
# 2. YOLO
# ============================================================
KMODEL_PATH = "/sdcard/yolo11n_det_320fk.kmodel"
LABELS = ["frame"]
MODEL_W, MODEL_H = 320, 320
CONF_THRESH = 0.35
NMS_THRESH = 0.45
MAX_BOX = 10

# YOLO 输出 bbox 的坐标系：
#   True  = 让 libs 直接输出的 DET(1920x1080) 坐标系（推荐先试这个）
#   False = libs 只输出 AI(640x360) 坐标系，自己乘 3 换算过去
YOLO_USE_DET_COORD = True

# ============================================================
# 3. 灰度阈值与精定位判据（沿用 01 已验证的参数，1920x1080 尺度）
# ============================================================
# 早先在均匀光照下测得 (56,255)，黑胶布 L<56。
# 但现场纸面有阴影时，黑框亮度沿边变化很大（暗的一侧 30~50，亮的一侧 60~80），
# (0,55) 只能选中最暗的一段 -> blob 只剩一小块 -> find_rects 报 area0.00。
# 所以这里把上界放宽到 90，让整圈黑框都落进来。
MEASURED_THRESHOLD = (90, 255)
FRAME_IS_SELECTED = False      # 选中的仍是亮面，黑胶布在 (0, 89)

BOX_SIDE_MIN = 150
BLACK_PIXELS_MIN = 8600
HOLLOW_MIN = 0.058
HOLLOW_MAX = 0.259
ASPECT_MIN = 0.30
REFINE_MAX_SIDE = 480
REFINE_PIXELS_MIN = 500
RECT_THRESHOLD = 1500

# ============================================================
# 4. ROI 与状态
# ============================================================
ROI_PAD_RATIO = 0.02          # 只外扩 2%：YOLO 的框本来就比黑框略大，
                              # 外扩太多会把纸外的暗区带进 blob 一起粘连
ROI_PAD_MIN = 14
LOST_MAX = 10
JUMP_RATIO = 0.20
PRINT_EVERY = 10
DEBUG_DRAW = True              # 画出 ROI 框（紫色）+ 打印坐标

# ============================================================
# 5. 串口
# ============================================================
UART_ENABLE = True
UART_ID = UART.UART2
UART_BAUDRATE = 115200
UART_TX_PIN = 5                # GPIO5 = UART2_TXD，庐山派排针第 11 脚
UART_RX_PIN = 6                # GPIO6 = UART2_RXD，排针第 13 脚
SEND_EVERY = 1
UART_MODE = 0                  # 0 = 二进制帧（给 STM32）；1 = ASCII 文本（调试）

FRAME_H0 = 0xAA
FRAME_H1 = 0x55
FRAME_LEN = 25

# ============================================================
# 全局
# ============================================================
sensor = None
yolo = None
uart = None
last_diag = (0, 0)             # 诊断：(find_rects 候选数, 被校验拒掉数)
last_reason = "-"             # 最近一次校验拒绝的原因
display_w = 800
display_h = 480
blob_range = (0, 55)
dark_range = (56, 255)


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
# 精定位（在 CHN0 的**相机图**上做，不是显示层）
# ============================================================
last_reason = "-"


def quad_is_valid(pts, sw, sh, ref_pts):
    global last_reason
    # find_rects 的顶点偶尔会轻微越出子图，给个 3% 的宽容度
    mx = sw * 0.03
    my = sh * 0.03
    for p in pts:
        if p[0] < -mx or p[0] > sw + mx or p[1] < -my or p[1] > sh + my:
            last_reason = "bounds"
            return False
    a = rect_area(pts)
    sub_area = float(sw * sh)
    if a < 0.25 * sub_area or a > 1.05 * sub_area:
        last_reason = "area%.2f" % (a / sub_area)
        return False
    edges = [dist2(pts[i], pts[(i + 1) % 4]) for i in range(4)]
    long_e2 = max(edges)
    short_e2 = min(edges)
    if short_e2 < 1:
        return False
    if long_e2 > 3.8 * short_e2 or long_e2 < 1.1 * short_e2:
        return False
    if ref_pts is not None:
        # 容差从 25% 长边放宽到 40%：min_corners 本身就偏，
        # 拿它当硬门槛会把正确的四边形也毙掉
        tol2 = (0.40 * 0.40) * long_e2
        for p in pts:
            if min(dist2(p, q) for q in ref_pts) > tol2:
                last_reason = "far_from_ref"
                return False
    last_reason = "ok"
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
        if bw < 20 or bh < 20:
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
    x, y, w, h = roi
    long_side = max(w, h)
    s = 1.0 if long_side <= REFINE_MAX_SIDE else REFINE_MAX_SIDE / float(long_side)
    sw = align16(max(16, int(w * s)))
    sh = max(16, int(h * s))

    sub = img.copy(roi=(x, y, w, h), x_size=sw, y_size=sh)
    sub = sub.to_grayscale(copy=True)

    ref = blob_min_corners(sub)

    global last_diag
    quad = None
    n_all = 0
    n_rej = 0
    try:
        binimg = sub.copy()
        binimg.binary([dark_range])
        best_area = 0
        for r in binimg.find_rects(threshold=RECT_THRESHOLD):
            n_all += 1
            pts = r.corners()
            if pts is None or len(pts) != 4:
                n_rej += 1
                continue
            if not quad_is_valid(pts, sw, sh, ref):
                n_rej += 1
                continue
            a = rect_area(pts)
            if a > best_area:
                best_area = a
                quad = pts
    except BaseException as e:
        print("find_rects 异常:", e)
    last_diag = (n_all, n_rej)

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
# YOLO 结果 -> bbox（CHN0 坐标系）
# ============================================================
def pick_box(res, img_w, img_h):
    """
    从 YOLO 结果里挑黑框。

    优先选「完整落在画面内、不贴边」的框：纸只露出一半时，
    模型常在「纸」和「画面边缘的暗区」之间摇摆（x=0 那种），
    贴边的框多半是误检。实在没有就退回面积最大的。
    """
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
        if w < 40 or h < 40:
            continue
        a = w * h
        cand = (x, y, w, h, scores[i])
        if a > best_any_a:
            best_any_a = a
            best_any = cand
        # 距四条边至少 3px 才算「完整可见」
        if x > 3 and y > 3 and (x + w) < (img_w - 3) and (y + h) < (img_h - 3):
            if a > best_in_a:
                best_in_a = a
                best_in = cand
    if best_in is not None:
        return best_in
    return best_any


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
# 初始化
# ============================================================
def camera_init():
    global sensor, display_w, display_h

    if DISPLAY_MODE == "HDMI":
        display_w, display_h = 1920, 1080
        Display.init(Display.LT9611, width=display_w, height=display_h, to_ide=True)
    elif DISPLAY_MODE == "LCD":
        display_w, display_h = 800, 480
        Display.init(Display.ST7701, width=display_w, height=display_h, to_ide=True)
    else:
        display_w, display_h = DISP_W, DISP_H
        Display.init(Display.VIRT, width=display_w, height=display_h, fps=60, to_ide=True)
    print("[cam] display %dx%d" % (display_w, display_h))

    sensor = Sensor(width=DET_W, height=DET_H, fps=30)
    sensor.reset()
    print("[cam] chn0 %dx%d RGB565" % (DET_W, DET_H))
    sensor.set_framesize(width=DET_W, height=DET_H, chn=CAM_CHN_ID_0)
    sensor.set_pixformat(Sensor.RGB565, chn=CAM_CHN_ID_0)

    print("[cam] chn1 %dx%d RGBP888" % (AI_W, AI_H))
    sensor.set_framesize(width=AI_W, height=AI_H, chn=CAM_CHN_ID_1)
    sensor.set_pixformat(Sensor.RGBP888, chn=CAM_CHN_ID_1)

    MediaManager.init()
    sensor.run()
    print("[cam] run ok")


def camera_deinit():
    global sensor
    if isinstance(sensor, Sensor):
        sensor.stop()
    Display.deinit()
    os.exitpoint(os.EXITPOINT_ENABLE_SLEEP)
    time.sleep_ms(100)
    MediaManager.deinit()


def yolo_init():
    global yolo
    print("[yolo] 加载模型 ...")
    yolo = YOLO11(task_type="detect", mode="video",
                  kmodel_path=KMODEL_PATH,
                  labels=LABELS,
                  rgb888p_size=[AI_W, AI_H],
                  model_input_size=[MODEL_W, MODEL_H],
                  display_size=([DET_W, DET_H] if YOLO_USE_DET_COORD
                                else [AI_W, AI_H]),
                  conf_thresh=CONF_THRESH,
                  nms_thresh=NMS_THRESH,
                  max_boxes_num=MAX_BOX,
                  debug_mode=0)
    yolo.config_preprocess()
    print("[yolo] ready")


# ============================================================
# 主循环
# ============================================================
def capture_picture():
    global sensor

    fps = time.clock()
    frame = 0
    lost = 0
    corners = None
    hold = None
    mode = None
    last_refine_frame = -9999
    last_box = None
    miss_box = 0
    last_res = None
    last_infer = 0

    while True:
        fps.tick()
        try:
            os.exitpoint()

            img = sensor.snapshot(chn=CAM_CHN_ID_0)      # 相机真图：精定位 + 显示
            img_ai = sensor.snapshot(chn=CAM_CHN_ID_1)   # RGBP888：喂 YOLO
            arr = img_ai.to_numpy_ref()

            if (frame % YOLO_EVERY == 0) or (last_res is None):
                t0 = time.ticks_ms()
                res = yolo.run(arr)
                t1 = time.ticks_ms()
                infer = t1 - t0
                last_infer = infer
                last_res = res
            else:
                res = last_res
                infer = last_infer

            box = pick_box(res, DET_W, DET_H)

            # YOLO 偶尔丢帧很正常，静态场景纸没动 —— 沿用上次的框，
            # 否则 det=N 一下就把已经算好的四角清掉了，输出来回跳。
            if box is not None:
                miss_box = 0
            else:
                miss_box += 1
                if last_box is not None and miss_box <= BOX_HOLD_MAX:
                    box = last_box
                else:
                    box = None

            if box is not None and not YOLO_USE_DET_COORD:
                k = DET_W / float(AI_W)
                box = (int(box[0] * k), int(box[1] * k),
                       int(box[2] * k), int(box[3] * k), box[4])
            roi = None

            # ---------- 精定位（在相机图上）----------
            if box is not None:
                roi = expand_roi(box, DET_W, DET_H)

                # 只在必要时才算四角：
                #   1) 还没有结果          2) 隔了很久          3) 框明显移动了
                need = (hold is None)
                # 已拿到 rect 就慢慢复查；还是 min_corners 就勤快点试，
                # 但不能每帧都试 —— find_rects 一次 30~50ms，会把 fps 拖死。
                interval = REFINE_INTERVAL if mode == "rect" else REFINE_RETRY
                if not need and (frame - last_refine_frame) >= interval:
                    need = True
                if not need and last_box is not None:
                    # 框相对上次变化超过 10% 长宽就重算（纸被挪动 / 相机转动）
                    dx = abs(box[0] - last_box[0])
                    dy = abs(box[1] - last_box[1])
                    dw = abs(box[2] - last_box[2])
                    dh = abs(box[3] - last_box[3])
                    if (dw > box[2] * BOX_MOVE_RATIO or
                            dh > box[3] * BOX_MOVE_RATIO or
                            dx > box[2] * BOX_MOVE_RATIO or
                            dy > box[3] * BOX_MOVE_RATIO):
                        need = True
                if need:
                    cs, m = refine_corners(img, roi)
                    if cs is not None:
                        last_refine_frame = frame
                        last_box = box
                else:
                    cs, m = hold, "keep"

                # rect 优先：已有 rect 时，别被这次的 min_corners 顶回去
                if cs is not None and hold is not None and mode == "rect" and m != "rect":
                    cs = hold
                    m = "keep"

                if cs is not None:
                    # find_rects 的直接结果（[rect]）优先，不做跳变抑制。
                    # 跳变抑制只在两次同类结果之间用 —— 否则一旦 hold 里
                    # 锁着 min_corners 那种"小方块"，正确的 rect 永远被拒。
                    if m != "rect" and hold is not None:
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
                            cs = hold
                            m = "hold"
                    corners = cs
                    hold = cs
                    mode = m
                    lost = 0
                else:
                    # 这一帧没算出来：保住旧四角，连续失败足够多才清空
                    lost += 1
                    if hold is not None:
                        corners = hold
                        mode = "hold"
            else:
                lost += 1

            if lost > LOST_MAX:
                corners = None
                hold = None
                mode = None

            # ---------- 画 ----------
            if box is not None:
                # 橙色 = YOLO 的 bbox
                img.draw_rectangle(cl(int(box[0]), 1, DET_W - 4),
                                   cl(int(box[1]), 1, DET_H - 4),
                                   cl(int(box[2]), 4, DET_W - 4),
                                   cl(int(box[3]), 4, DET_H - 4),
                                   color=(255, 160, 0), thickness=5)
                # 紫色 = 实际拿去精定位的 ROI
                if DEBUG_DRAW and roi is not None:
                    img.draw_rectangle(cl(roi[0], 1, DET_W - 4),
                                       cl(roi[1], 1, DET_H - 4),
                                       cl(roi[2], 4, DET_W - 4),
                                       cl(roi[3], 4, DET_H - 4),
                                       color=(255, 0, 255), thickness=3)
            if corners is not None:
                for i in range(4):
                    px = cl(int(corners[i][0]), 2, DET_W - 3)
                    py = cl(int(corners[i][1]), 2, DET_H - 3)
                    qx = cl(int(corners[(i + 1) % 4][0]), 2, DET_W - 3)
                    qy = cl(int(corners[(i + 1) % 4][1]), 2, DET_H - 3)
                    img.draw_line(px, py, qx, qy, color=(0, 255, 0), thickness=5)
                for i in range(4):
                    px = cl(int(corners[i][0]), 4, DET_W - 5)
                    py = cl(int(corners[i][1]), 4, DET_H - 5)
                    img.draw_circle(px, py, 14, color=(255, 0, 0), thickness=4)
                    img.draw_string_advanced(cl(px + 16, 0, DET_W - 80),
                                             cl(py - 50, 0, DET_H - 40),
                                             40, "P%d" % (i + 1), color=(255, 255, 0))

            # ---------- 显示（缩到屏幕）----------
            s = min(display_w / float(DET_W), display_h / float(DET_H))
            out_w = align16(max(16, int(DET_W * s)))
            out_h = max(16, int(DET_H * s))
            if out_w == DET_W and out_h == DET_H:
                view = img
            else:
                view = img.copy(x_size=out_w, y_size=out_h)
            view.draw_string_advanced(10, 10, 30,
                                      "det=%d inf=%dms fps=%d %s" % (
                                          1 if box is not None else 0, infer,
                                          int(fps.fps()), mode if mode else "-"),
                                      color=(0, 255, 0))
            Display.show_image(view, x=(display_w - out_w) // 2,
                               y=(display_h - out_h) // 2)

            view = None
            img = None
            img_ai = None
            gc.collect()

            # ---------- 串口 ----------
            ok = (corners is not None)
            if UART_MODE == 0:
                if frame % SEND_EVERY == 0:
                    send_frame(ok, DET_W, DET_H, corners if ok else None)
            else:
                if frame % 5 == 0:
                    send_ascii(ok, DET_W, DET_H, corners if ok else None)

            # ---------- 日志 ----------
            frame += 1
            if frame == 1 or frame % PRINT_EVERY == 0:
                bs = "-"
                rs = "-"
                if box is not None:
                    bs = "(%d,%d,%d,%d)" % (int(box[0]), int(box[1]),
                                            int(box[2]), int(box[3]))
                if roi is not None:
                    rs = "(%d,%d,%d,%d)" % roi
                if corners is not None:
                    ps = [[int(c[0] + 0.5), int(c[1] + 0.5)] for c in corners]
                    print("#%d box=%s P=%s [%s] rects=%d/%d(%s) det=Y fps=%d" % (
                        frame, bs, ps, mode,
                        last_diag[1], last_diag[0], last_reason, int(fps.fps())))
                else:
                    print("#%d box=%s no corners rects=%d/%d det=%s lost=%d fps=%d" % (
                        frame, bs,
                        last_diag[1], last_diag[0],
                        "Y" if box is not None else "N",
                        lost, int(fps.fps())))

        except KeyboardInterrupt as e:
            print("user stop:", e)
            break
        except BaseException as e:
            show_exc(e)
            break


def main():
    os.exitpoint(os.EXITPOINT_ENABLE)
    cam_ok = False
    try:
        print("=== 静态靶面四点打靶（YOLO 粗定位 + 几何精定位）===")
        print("版本:", SCRIPT_VERSION)

        build_ranges()
        uart_init()

        # 顺序：先相机（占 media buffer），再 YOLO（libs 自己管 KPU 内存）。
        # 若在 [yolo] 加载模型 卡死，把这两段互换再试。
        camera_init()
        cam_ok = True
        yolo_init()

        capture_picture()
    except BaseException as e:
        show_exc(e)
    finally:
        try:
            if yolo is not None:
                yolo.deinit()
        except BaseException:
            pass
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

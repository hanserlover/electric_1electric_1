# -*- coding: utf-8 -*-
# A题(2) 静态靶面四点打靶 —— YOLO + 激光光斑版
#
# 需求：标定激光点位置 + 传框中心点给 STM32
#
# 为什么不用 PipeLine（08 的做法）：
#   PipeLine 只给 numpy planar 帧，做不了 LAB 颜色检测；
#   而 osd_img 里没有相机画面（07 踩过这个坑）。
#   要做光斑检测就必须拿到 image 对象，所以用 Sensor 双通道。
#
# 架构：
#   CHN0  640x480 RGB565   -> 光斑检测（image）+ 显示
#   CHN1  640x360 RGBP888  -> to_numpy_ref() -> YOLO
#
# YOLO 的 display_size 设成 CHN0 尺寸，bbox 坐标天然与 CHN0 对齐，零换算。
#
# 输出（34 字节帧，与 01 一致）：
#   AA 55 22 | valid | imgW imgH | cx cy | lx ly | spotValid | P1..P4 | sum
#   其中 cx,cy 就是 YOLO 框的中心点
#
# 角点顺序（题目图2）：P1 左下 / P2 右下 / P3 右上 / P4 左上

import os, sys, gc, time, math

from media.sensor import *
from media.display import *
from media.media import *
from machine import FPIOA, UART
from libs.YOLO import YOLO11
from libs.Utils import *

SCRIPT_VERSION = "09-yolo-spot-v14 lum"

# ============================================================
# 1. 显示与采集
# ============================================================
DISPLAY_MODE = "LCD"           # LCD=板载屏幕800x480 / VIRT=IDE / HDMI
# 摄像头接在哪个 MIPI 接口：0=CSI0  1=CSI1  2=CSI2
SENSOR_ID = 2
DET_W, DET_H = 640, 480        # CHN0：光斑检测 + 显示
AI_W, AI_H = 640, 360          # CHN1：给 YOLO（16:9）

TO_IDE = True                  # 脱机可设 False

# ============================================================
# 2. YOLO
# ============================================================
KMODEL_PATH = "/sdcard/yolo11n_det_224.kmodel"
LABELS = ["frame"]
MODEL_W, MODEL_H = 224, 224     # 新模型输入 224x224
CONF_THRESH = 0.35
NMS_THRESH = 0.45
MAX_BOX = 10

# ============================================================
# 3. 激光光斑（LAB 阈值）
# ============================================================
# 蓝色激光：亮度高 + B 通道明显为负
SPOT_ENABLE = True
# 调试用：把当前帧存成 /sdcard/live.jpg（每 2 秒覆盖一次）。
# 用来在 PC 上精确测量激光点的真实 LAB 值，而不是靠猜阈值。
# 调完阈值后设 False。
DUMP_ENABLE = True
DUMP_EVERY = 40                # 每 N 帧存一次（约 2 秒）
# 判据说明：
#   L 亮度：激光点要「够亮」。原来 55~100 的窗口太窄——
#           光斑打到黑胶布上时能量被吸收，L 会掉到 50~70，
#           低于下限就被排除，表现为「在黑框附近不断跳动」。
#   B 蓝度：真正区分蓝紫激光的通道，B 强负 = 蓝（纸/框/反光的 B 都接近 0）。
#   A     ：激光在 A 上不特殊，保持宽范围。
SPOT_THRESHOLD = (40, 130, -45, 35, -90, -20)
# 黑框不反光，光斑直径会从 8~10px 缩到 2~3px，甚至 1~2px，
# 下限设 3 会在边界上反复横跳，降到 1。
SPOT_PIXELS_MIN = 1            # 光斑最小像素数
SPOT_MIN_LUM = 60             # 最低亮度，太暗的蓝色块不是激光点
SPOT_MAX_SIDE = 40             # 边长超过这个的块不像光斑

# ============================================================
# 4. 串口
# ============================================================
UART_ENABLE = True
UART_ID = UART.UART2
UART_BAUDRATE = 115200
UART_TX_PIN = 5                # GPIO5 = UART2_TXD，排针第 11 脚
UART_RX_PIN = 6                # GPIO6 = UART2_RXD，排针第 13 脚
UART_MODE = 0                  # 0 = 34 字节二进制；1 = ASCII 调试
SEND_INTERVAL_MS = 50

FRAME_H0 = 0xAA
FRAME_H1 = 0x55
FRAME_LEN = 34

# ============================================================
# 5. 其它
# ============================================================
DRAW_LEVEL = 1                 # 0=只状态栏 1=框+四角+光斑 2=再加ROI
# 在画面正中心画一个白色圆圈+十字，仅用于目视核对（不参与任何计算、不传输）。
# 等不需要时把 CENTER_MARK 设 False 即可，不影响其它逻辑。
CENTER_MARK = True
PRINT_EVERY = 10
SHOW_EVERY = 1

# ============================================================
# 全局
# ============================================================
sensor = None
yolo = None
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
    """34 字节：中点 + 激光 + 四角（全 u16 绝对坐标）"""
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
# 光斑检测（CHN0 的 image 对象，彩色）
# ============================================================
LAST_SPOT = [None]        # 上一帧的激光位置，用于连续性约束


def point_in_quad(px, py, quad, expand=1.15):
    """判断点是否落在四边形内（含少量外扩，允许光斑压在框边上）。

    quad 按 P1左下 P2右下 P3右上 P4左上 排列。
    用叉积判断：点在同一侧的所有边内，即在四边形内。
    expand > 1 时先绕中心放大四边形，给边缘留余量。
    """
    cx = sum(q[0] for q in quad) / 4.0
    cy = sum(q[1] for q in quad) / 4.0
    pts = [(cx + (q[0] - cx) * expand, cy + (q[1] - cy) * expand) for q in quad]

    sign = 0
    for i in range(4):
        x1, y1 = pts[i]
        x2, y2 = pts[(i + 1) % 4]
        cross = (x2 - x1) * (py - y1) - (y2 - y1) * (px - x1)
        if cross > 0.0001:
            s = 1
        elif cross < -0.0001:
            s = -1
        else:
            continue
        if sign == 0:
            sign = s
        elif sign != s:
            return False
    return True


def _blob_brightness(img, b):
    """取 blob 中心的平均亮度。激光点是画面里最亮的蓝点，
    蓝色塑料件/反光的亮度明显低，用它做权重能把两者分开。"""
    try:
        cx = b.cx()
        cy = b.cy()
        st = img.get_statistics(roi=(max(0, cx - 2), max(0, cy - 2), 5, 5))
        return float(st.l_mean())
    except BaseException:
        return 0.0


def _scan_spots(img, quad, expand):
    """在给定四边形范围内（expand 倍外扩）扫一次候选点，返回最佳 blob"""
    prev = LAST_SPOT[0]
    best = None
    best_score = -1.0
    try:
        for b in img.find_blobs([SPOT_THRESHOLD],
                                pixels_threshold=SPOT_PIXELS_MIN,
                                area_threshold=SPOT_PIXELS_MIN):
            if b.w() > SPOT_MAX_SIDE or b.h() > SPOT_MAX_SIDE:
                continue
            if quad is not None:
                if not point_in_quad(b.cx(), b.cy(), quad, expand):
                    continue
            px = b.pixels()
            lum = _blob_brightness(img, b)
            if lum < SPOT_MIN_LUM:
                continue          # 太暗，不是激光点
            # 评分 = 像素数 × (亮度/100)²，亮度权重高，暗的蓝块被压下去
            score = float(px) * (lum / 100.0) * (lum / 100.0)
            if prev is not None:
                dx = b.cx() - prev[0]
                dy = b.cy() - prev[1]
                d = math.sqrt(dx * dx + dy * dy)
                score = score / (1.0 + d / 20.0)
            if score > best_score:
                best_score = score
                best = b
    except BaseException as e:
        print("[spot] 异常:", e)
        return None
    return best


def find_laser_spot(img, inside_quad=None):
    """分级搜索蓝色激光点。

    为什么分级：
      只用「靶纸内」会漏掉激光还没打到靶纸上的阶段（用户实测：
      激光移到靶纸外就完全识别不到）。但完全不限范围又会捡到
      激光头/墙面/桌角的反光。
      所以按可信度从高到低依次放宽，先信任物理约束，再退回全景。

    级别：
      1. 靶纸内（1.05 倍，几乎不外扩）   —— 打靶稳态，最可靠
      2. 靶纸外扩 2.2 倍                —— 激光刚偏移一点
      3. 全图（不限制）                  —— 激光还在靶纸外

    每级都用「像素数 / (1 + 到上一帧距离/20)」评分，保持时间连续性。
    """
    if inside_quad is not None:
        b = _scan_spots(img, inside_quad, 1.05)
        if b is not None:
            LAST_SPOT[0] = (b.cx(), b.cy())
            return (b.cx(), b.cy(), b.pixels())
        b = _scan_spots(img, inside_quad, 2.2)
        if b is not None:
            LAST_SPOT[0] = (b.cx(), b.cy())
            return (b.cx(), b.cy(), b.pixels())

    if inside_quad is not None:
        # 第 3 级：靶纸 3.5 倍范围。不用全图 —— 全图会捡到画面角落的
        # 蓝色杂物（实测 spot 报告 (401,150)，而真实激光点在 (400,260)）。
        b = _scan_spots(img, inside_quad, 3.5)
    else:
        b = _scan_spots(img, None, 1.0)
    if b is None:
        LAST_SPOT[0] = None
        return None
    LAST_SPOT[0] = (b.cx(), b.cy())
    return (b.cx(), b.cy(), b.pixels())


# ============================================================
# YOLO 结果
# ============================================================
def pick_box(res):
    """挑面积最大、且完整落在画面内的框"""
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
        if x > 2 and y > 2 and (x + w) < (DET_W - 2) and (y + h) < (DET_H - 2):
            if a > best_in_a:
                best_in_a = a
                best_in = cand
    return best_in if best_in is not None else best_any


def bbox_to_corners(box):
    """bbox -> P1左下 P2右下 P3右上 P4左上"""
    x, y, w, h = box[0], box[1], box[2], box[3]
    return [[x, y + h], [x + w, y + h], [x + w, y], [x, y]]


# ============================================================
# 初始化
# ============================================================
def camera_init():
    global sensor, display_w, display_h

    if DISPLAY_MODE == "HDMI":
        display_w, display_h = 1920, 1080
        Display.init(Display.LT9611, width=display_w, height=display_h, to_ide=TO_IDE)
    elif DISPLAY_MODE == "LCD":
        display_w, display_h = 800, 480
        Display.init(Display.ST7701, width=display_w, height=display_h, to_ide=TO_IDE)
    else:
        display_w, display_h = DET_W, DET_H
        Display.init(Display.VIRT, width=display_w, height=display_h, fps=30, to_ide=TO_IDE)
    print("[cam] display %dx%d" % (display_w, display_h))

    print("[cam] sensor id=%d" % SENSOR_ID)
    sensor = Sensor(id=SENSOR_ID, width=DET_W, height=DET_H)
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
    try:
        if isinstance(sensor, Sensor):
            sensor.stop()
    except BaseException:
        pass
    try:
        Display.deinit()
    except BaseException:
        pass
    os.exitpoint(os.EXITPOINT_ENABLE_SLEEP)
    time.sleep_ms(100)
    try:
        MediaManager.deinit()
    except BaseException:
        pass


def yolo_init():
    global yolo
    print("[yolo] 加载模型 ...")
    yolo = YOLO11(task_type="detect", mode="video",
                  kmodel_path=KMODEL_PATH,
                  labels=LABELS,
                  rgb888p_size=[AI_W, AI_H],
                  model_input_size=[MODEL_W, MODEL_H],
                  display_size=[DET_W, DET_H],   # bbox 直接落在 CHN0 坐标系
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
    last_send = 0

    while True:
        fps.tick()
        try:
            os.exitpoint()

            img0 = sensor.snapshot(chn=CAM_CHN_ID_0)      # 光斑 + 显示
            img1 = sensor.snapshot(chn=CAM_CHN_ID_1)      # 给 YOLO
            arr = img1.to_numpy_ref()

            # ---------- 光斑 ----------

            # ---------- YOLO ----------
            t0 = time.ticks_ms()
            res = yolo.run(arr)
            infer = time.ticks_ms() - t0

            box = pick_box(res)
            corners = bbox_to_corners(box) if box is not None else None
            # 激光点必须在靶纸四边形内部（含 15% 外扩），排除靶纸外的反光
            spot = find_laser_spot(img0, corners) if SPOT_ENABLE else None

            # ---------- 导出当前帧（调试用）----------
            if DUMP_ENABLE and frame % DUMP_EVERY == 0:
                try:
                    _jpg = img0.compress(quality=92)
                    _f = open("/sdcard/live.jpg", "wb")
                    _f.write(_jpg)
                    _f.close()
                    print("[dump] /sdcard/live.jpg  spot=%s" % (str(spot),))
                except BaseException as _e:
                    print("[dump] fail:", _e)

            # ---------- 绘制 ----------
            if frame % SHOW_EVERY == 0:
                if CENTER_MARK:
                    mcx = DET_W // 2
                    mcy = DET_H // 2
                    img0.draw_circle(mcx, mcy, 22, color=(255, 255, 255), thickness=2)
                    img0.draw_cross(mcx, mcy, color=(255, 255, 255),
                                    size=14, thickness=2)
                    img0.draw_string_advanced(mcx + 26, mcy - 12, 18,
                                              "center", color=(255, 255, 255))

                if DRAW_LEVEL >= 1 and box is not None:
                    img0.draw_rectangle(int(box[0]), int(box[1]),
                                        int(box[2]), int(box[3]),
                                        color=(255, 160, 0), thickness=3)
                if DRAW_LEVEL >= 1 and corners is not None:
                    for i in range(4):
                        px = int(corners[i][0])
                        py = int(corners[i][1])
                        qx = int(corners[(i + 1) % 4][0])
                        qy = int(corners[(i + 1) % 4][1])
                        img0.draw_line(px, py, qx, qy, color=(0, 255, 0), thickness=2)
                    for i in range(4):
                        px = max(2, min(DET_W - 3, int(corners[i][0])))
                        py = max(2, min(DET_H - 3, int(corners[i][1])))
                        img0.draw_circle(px, py, 7, color=(255, 0, 0), thickness=2)
                        img0.draw_string_advanced(
                            max(0, min(DET_W - 46, px + 9)),
                            max(0, min(DET_H - 28, py - 26)),
                            20, "P%d" % (i + 1), color=(255, 255, 0))
                if corners is not None:
                    ccx = int(sum(q[0] for q in corners) / 4.0)
                    ccy = int(sum(q[1] for q in corners) / 4.0)
                    img0.draw_cross(ccx, ccy, color=(255, 0, 255),
                                    size=10, thickness=2)
                if spot is not None:
                    img0.draw_circle(int(spot[0]), int(spot[1]), 12,
                                     color=(0, 255, 255), thickness=3)
                    img0.draw_cross(int(spot[0]), int(spot[1]),
                                    color=(0, 255, 255), size=8, thickness=2)
                img0.draw_string_advanced(
                    8, 6, 24,
                    "det=%d inf=%dms fps=%d %s" % (
                        1 if box is not None else 0, infer, int(fps.fps()),
                        ("spot(%d,%d)" % (spot[0], spot[1])) if spot else "no-spot"),
                    color=(0, 255, 0))

                # 缩放到屏幕
                sc = min(display_w / float(DET_W), display_h / float(DET_H))
                ow = max(16, int(DET_W * sc)) // 16 * 16
                oh = max(16, int(DET_H * sc))
                if ow == DET_W and oh == DET_H:
                    view = img0
                else:
                    view = img0.copy(x_size=ow, y_size=oh)
                Display.show_image(view, x=(display_w - ow) // 2,
                                   y=(display_h - oh) // 2)
                view = None

            # ---------- 串口 ----------
            now = time.ticks_ms()
            if ms_diff(now, last_send) >= SEND_INTERVAL_MS:
                last_send = now
                ok = (corners is not None)
                if UART_MODE == 0:
                    send_frame(ok, DET_W, DET_H, corners if ok else None, spot)
                else:
                    send_ascii(ok, DET_W, DET_H, corners if ok else None, spot)

            # ---------- 日志 ----------
            frame += 1
            if frame == 1 or frame % PRINT_EVERY == 0:
                if corners is not None:
                    ps = [[int(c[0] + 0.5), int(c[1] + 0.5)] for c in corners]
                    bs = "(%d,%d,%d,%d)" % (int(box[0]), int(box[1]),
                                            int(box[2]), int(box[3]))
                    print("#%d box=%s P=%s spot=%s det=Y fps=%d" % (
                        frame, bs, ps,
                        ("(%d,%d)" % (spot[0], spot[1])) if spot else "-",
                        int(fps.fps())))
                else:
                    print("#%d det=N spot=%s fps=%d" % (
                        frame,
                        ("(%d,%d)" % (spot[0], spot[1])) if spot else "-",
                        int(fps.fps())))

            img0 = None
            img1 = None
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
        print("=== 静态靶面四点打靶（YOLO + 激光光斑）===")
        print("版本:", SCRIPT_VERSION)

        uart_init()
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

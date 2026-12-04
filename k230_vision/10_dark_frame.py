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

SCRIPT_VERSION = "10 two-stage v14 gray100"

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
# 为什么不用 find_rects：
#   apriltag 为黑白方块标记设计，对「细边框」不敏感。实测 640x480 只有 2fps、
#   213x160 更糟（黑胶布只剩 2~3 像素，梯度聚不起来），表现为「偶尔才能捕捉到」。
# 改为找「白纸面」——纸是画面里最大的亮且中性色实心块，find_blobs 擅长，且快。
# L 下限从 49 提到 80：黑胶布的 L 大约 50~70，原来的下限会把黑框
# 也算成「纸面」，导致纸和白板连成一整块（实测 39%），怎么都切不开。
# 灰度二元组 (min, max)。用 IDE 阈值编辑器实测 81~255 效果最好：
# 二值图里白纸是完整白块、黑框和背景全黑，纸面既没被黑框切开也没和背景粘连。
# 比 LAB 六元组更稳（LAB 的 A/B 对光照变化敏感，灰度只看亮度）。
# 下限从 81 提到 100：81 时黑胶布的灰度也在范围内，被算成「亮」，
# 于是黑框把纸和白板隔不开，find_blobs 只返回 1 个「白板+纸」的大块（34%）。
# 提高下限让黑框落回「暗」，纸内部和白板才会被切成两块。
PAPER_THRESHOLD = (100, 255)
# 暗框：黑胶布是「暗色细环」。白板再亮也不含暗像素，所以这条路不受白板干扰。
DARK_THRESHOLD = (0, 78)       # 灰度阈值；与上面的 L 下限配合，78 以下算胶布
DARK_PIXELS_MIN = 40
DARK_AREA_MIN = 0.002          # 黑框占画面面积下限（环本身很小）
DARK_AREA_MAX = 0.40
DARK_HOLLOW_MAX = 0.75         # 环的填充率必须低（空心）才像框
DARK_ASPECT_MIN = 1.05
DARK_ASPECT_MAX = 1.95
PAPER_PIXELS_MIN = 300
PAPER_AREA_MIN = 0.004         # 占画面面积下限
PAPER_AREA_MAX = 0.60          # 上限
PAPER_SOLID_MIN = 0.62         # 实心度；白板被纸的黑框挖空后是环形，实心度会掉下去
TAPE_EXPAND = 1.095            # 胶布 10mm / 纸宽 210mm = 4.76%，两侧各一条
FILTER_DIAG = [""]

# 临时标定用：打印画面中央区域的平均 LAB 值。
# 用法：把靶纸白纸面对准画面正中央的白圈，看终端输出的 [lab] L=? A=? B=?
# 拿到数值后把 PAPER_THRESHOLD 设成 L=(L-25, L+25)、A/B=(A±20, B±20) 即可。
PRINT_LAB = True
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
def _blob_to_pts(b):
    """blob -> 四点（优先 min_corners 的旋转矩形，失败则用 rect）"""
    try:
        mc = b.min_corners()
    except BaseException:
        mc = None
    if mc is not None and len(mc) == 4:
        pts = []
        ok = True
        for q in mc:
            if isinstance(q, (tuple, list)):
                pts.append((float(q[0]), float(q[1])))
            else:
                ok = False
                break
        if ok:
            return pts
    x, y, w2, h2 = b.rect()
    return [(x, y + h2), (x + w2, y + h2), (x + w2, y), (x, y)]


def find_paper_bbox(img):
    """第一段：find_blobs 粗定位纸面，返回 (blob, 诊断)"""
    total = float(DET_W * DET_H)
    best = None
    best_score = -1.0
    reasons = []
    try:
        blobs = img.find_blobs([PAPER_THRESHOLD],
                               pixels_threshold=PAPER_PIXELS_MIN,
                               area_threshold=PAPER_PIXELS_MIN,
                               merge=True)
    except BaseException as e:
        return None, "blobfail"
    for b in blobs:
        bw = b.w()
        bh = b.h()
        if bw < 24 or bh < 24:
            reasons.append("tiny")
            continue
        px = b.pixels()
        fill = px / total
        if fill < PAPER_AREA_MIN or fill > PAPER_AREA_MAX:
            reasons.append("f%.3f" % fill)
            continue
        asp = max(bw, bh) / max(1e-6, min(bw, bh))
        if asp < 1.05 or asp > 1.80:
            reasons.append("asp%.2f" % asp)
            continue
        solid = px / float(bw * bh)
        if solid < PAPER_SOLID_MIN:
            reasons.append("sol%.2f" % solid)
            continue
        s_asp = 1.0 - abs(asp - A4_RATIO) / A4_RATIO
        score = s_asp * 2.0 + solid * 2.0 + min(fill, 0.15) * 8.0
        reasons.append("OK%.2f" % score)
        if score > best_score:
            best_score = score
            best = b
    if best is None:
        # 打印前几个候选的尺寸，便于判断阈值松紧
        info = ""
        for b in blobs[:3]:
            info += " [%dx%d px%d]" % (b.w(), b.h(), b.pixels())
        print("[blob] n=%d%s" % (len(blobs), info))
        return None, "nopaper(%d)%s" % (len(blobs), (":" + reasons[0]) if reasons else "")
    return best, reasons[-1]


def find_frame(img):
    """两段式：先 find_blobs 粗定位纸面，再在该 ROI 内 find_rects 出四边形。

    为什么必须两段：
      find_rects(apriltag) 对细边框不敏感，全图跑必然失败（实测"偶尔捕捉到"）。
      但把搜索范围缩到纸面附近几十像素后，黑框占的像素比例大幅提高，
      梯度就够强了 —— 同一个函数，输入范围决定成败。

    返回 (四角, 诊断)。四角按 P1左下 P2右下 P3右上 P4左上。
    """
    global LAST_DIAG

    paper, pdiag = find_paper_bbox(img)
    if paper is None:
        LAST_DIAG = pdiag
        return None, LAST_DIAG

    x, y, pw, ph = paper.rect()
    # ROI 外扩 25%，保证把黑胶布整个包进来
    pad = max(16, int(max(pw, ph) * 0.25))
    rx = max(0, x - pad)
    ry = max(0, y - pad)
    rw = min(DET_W - rx, pw + pad * 2)
    rh = min(DET_H - ry, ph + pad * 2)
    if rw < 24 or rh < 24:
        LAST_DIAG = "roi-tiny"
        return None, LAST_DIAG

    pts = None
    how = ""

    # 第二段：小 ROI 内找四边形（能贴合梯形）
    try:
        rects = img.find_rects(threshold=RECT_THRESHOLD,
                               roi=(rx, ry, rw, rh))
    except BaseException:
        rects = []

    best = None
    best_score = -1.0
    for r in rects:
        cs = r.corners()
        if len(cs) != 4:
            continue
        q = order_quad([(float(c[0]), float(c[1])) for c in cs])
        w1 = math.sqrt((q[1][0] - q[0][0]) ** 2 + (q[1][1] - q[0][1]) ** 2)
        h1 = math.sqrt((q[3][0] - q[0][0]) ** 2 + (q[3][1] - q[0][1]) ** 2)
        if w1 < 16 or h1 < 16:
            continue
        asp = max(w1, h1) / max(1e-6, min(w1, h1))
        if asp < 1.02 or asp > 2.20:
            continue
        qa = quad_area(q)
        if qa < (pw * ph) * 0.35:
            continue
        score = 1.0 - abs(asp - A4_RATIO) / A4_RATIO + min(qa / float(pw * ph), 2.0) * 0.5
        if score > best_score:
            best_score = score
            best = q

    if best is not None:
        pts = best
        how = "rect"
    else:
        # 兜底：用纸面 blob 的最小外接矩形（只能旋转矩形）
        pts = order_quad(_blob_to_pts(paper))
        pts = order_quad([(p[0], p[1]) for p in pts])
        how = "min"

    # 外扩：纸面(内框) -> 黑框(外框)
    cx = sum(q[0] for q in pts) / 4.0
    cy = sum(q[1] for q in pts) / 4.0
    pts = [(cx + (q[0] - cx) * TAPE_EXPAND,
            cy + (q[1] - cy) * TAPE_EXPAND) for q in pts]

    LAST_DIAG = "%s/%s" % (how, pdiag)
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
            corners, diag = find_frame(img)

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
                                          int(fps.fps()), diag[:26]),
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

            if PRINT_LAB and frame % 15 == 0:
                try:
                    st = img.get_statistics(roi=(DET_W // 2 - 90, DET_H // 2 - 60, 180, 120))
                    print("[lab] L=%d A=%d B=%d" % (st.l_mean(), st.a_mean(), st.b_mean()))
                except BaseException:
                    pass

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

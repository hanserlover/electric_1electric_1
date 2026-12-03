# -*- coding: utf-8 -*-
# 静态靶面四点打靶 —— 视觉第一步：识别靶纸方框并放大识别区域
#
# 结构照 CanMV 官方示例写：
#   resources/examples/11-Feature-Detection/find_rects.py
#   resources/examples/11-Feature-Detection/find_blobs.py
#   resources/examples/17-Sensor/camera_manual_exposure_lcd.py
#
# 流程：
#   1. 全图缩一半，find_blobs 用实测灰度阈值找靶纸方框 → 得到外接矩形
#   2. 把这个框（外扩一点）锁定成 ROI，此后只在框内工作
#   3. 框内裁切+缩放到长边 480 → 二值化（框为暗）→ find_rects 求四个角点
#   4. 显示时把框内画面放大铺满屏幕（就是题目要的「放大识别区域」）
import time, os, gc, sys, math

from media.sensor import *
from media.display import *
from media.media import *
from machine import FPIOA, UART

# ============================================================
# 1. 显示模式：三选一
# ============================================================
DISPLAY_MODE = "LCD"       # LCD=板载屏幕(800x480 ST7701)；VIRT=只推 IDE 帧缓冲；HDMI=外部显示器

# 脱机运行：没有 IDE 时把 to_ide 关掉，避免往不存在的帧缓冲推流
TO_IDE = True                  # 连 IDE 调试时 True；纯脱机可设 False
# 运行日志写 SD 卡：脱机时没有终端，出问题只能靠这个文件排查
LOG_PATH = "/sdcard/k230_run.log"
LOG_ENABLE = True

# ===========   =================================================
# 2. 采集参数
# ============================================================
SENSOR_MODE_NAME = "VGA"       # 640x480，用 media.sensor 的标准常量保证原生输出
SENSOR_ID = 0                  # 摄像头接口：0=CSI0  1=CSI1  2=CSI2
DETECT_WIDTH = ALIGN_UP(640, 16)
DETECT_HEIGHT = 480
COARSE_SCALE = 2           # 缩一半处理（960x540，快约 4 倍）：纸面 445x309 -> 222x154 仍够大
COARSE_W = ALIGN_UP(DETECT_WIDTH // COARSE_SCALE, 16)
COARSE_H = DETECT_HEIGHT // COARSE_SCALE

# ============================================================
# 3. 灰度阈值（你实测值）
# ============================================================
MEASURED_THRESHOLD = (49, 255)    # 与纸面下界一致：黑框判为 L<49

# 这个范围在二值图里选中的是「纸面/亮背景」，黑胶布比它更暗（L < 56），
# 所以这里必须是 False：黑框落在 (0, 55) 这一侧。
#   False = 黑框在阈值之外 → 找框用 (0,55)，二值化用 (56,255) 让亮面变白、黑框变暗
#   True  = 黑框正好被阈值选中（换纸/换光后可能出现）
# 判断依据：串口第一条日志里的 density
#   0.05 ~ 0.40 → 找对了，是黑框环
#   接近 1.0    → 选中的是纸面，把本项反过来
FRAME_IS_SELECTED = False

# ============================================================
# 4. 找框判据（已按实测填好：靶纸框 596x434、pixels 43126、density 0.144）
#    靶纸放远检不到时，把 BOX_SIDE_MIN / BLACK_PIXELS_MIN 按比例调小
# ============================================================
BOX_SIDE_MIN = 24          # 640 尺度
BLACK_PIXELS_MIN = 114     # 640 尺度
HOLLOW_MIN = 0.060         # 阈值降到 40 后 den 会整体下降，这里先保守；
                              # 若误检大暗块仍混入，再逐步提到 0.09/0.11
HOLLOW_MAX = 0.310         # 实测 den=0.172，向上留余量
ASPECT_MIN = 0.30          # 短边/长边 下限（A4 = 0.707）
MOVE_TOL = 40              # 连续两帧框位置差多少以内算稳定（缩小图尺度）
NEED_STABLE = 2            # 连续几帧稳定才锁定

# ============================================================
# 5. 锁定 ROI 与框内精定位
# ============================================================
ROI_PAD_RATIO = 0.06       # 锁定 ROI 外扩比例
ROI_PAD_MIN = 14           # 外扩最小值（缩小图尺度 px）
REFINE_MAX_SIDE = 480      # 框内小图长边上限（px）
REFINE_PIXELS_MIN = 500    # 框内找暗环时的最小像素（480 长边子图上）
RECT_THRESHOLD = 5000      # find_rects 梯度门限（仅备用方案用）
LOST_MAX = 10              # 连续丢失多少帧后解锁重搜

JUMP_RATIO = 0.20         # 新四点相对上一帧跳变超过平均边长的 20% 就沿用上一帧
PRINT_EVERY = 10
# 显示刷新间隔：show_image 640x480 约 10~15ms，是每帧最大的单项开销。
# 改成 2 表示每 2 帧刷一次画面 —— 识别照常每帧跑，fps 会明显上去，
# 代价是画面看起来略卡（但读数是每帧都在更新的）。
SHOW_EVERY = 1             # 每帧刷新显示（画面流畅）；调大可以提 fps 但画面会卡
# 显示总开关：设 False 时完全不调 show_image，用来测量显示到底占多少时间。
# 纯串口调试时可以一直关着，fps 会明显提高。
SHOW_ENABLE = True          # True = 显示画面；设 False 可测无显示的 fps
WARMUP_FRAMES = 20         # 前 N 帧只显示不检测，等自动曝光稳定
# 黑框最多占画面多少面积。
# 实测两种情况：真框 den=0.15 时可达 941x782 = 35%（纸离得近）；
# 误检大暗块 den=0.08 时约 34%。两者尺寸相近，不能只按面积分。
# 放到 0.45 先保证不误杀真框，区分交给 den（真框 0.15 / 误检 0.08）。
MAX_BOX_RATIO = 0.45

# 中心区域先验：靶纸一定在画面中间，四周的暗背景（桌椅/柜子）
# 灰度和黑胶布重叠，靠阈值分不开，只能靠位置排除。
# 只接受「中心落在画面中央 CENTER_W x CENTER_H 范围内」的候选框。
# 白纸优先定位：纸面是画面里最亮的区，比黑框(和暗背景同灰度)好认得多
# ---- 激光光斑检测 ----
# 现场确认：蓝色激光点在纸面上清晰可见，颜色与纸/黑框完全不同。
# LAB 阈值：(L_min,L_max, A_min,A_max, B_min,B_max)
#   蓝色激光：亮度高(L 高)，B 通道偏负(蓝)
SPOT_ENABLE = True
SPOT_THRESHOLD = (55, 100, -45, 35, -90, -20)
SPOT_PIXELS_MIN = 3           # 光斑只有几个像素，门槛要低

PAPER_FIRST = True
# 纸面阈值：6 元组 = LAB (L_min,L_max, A_min,A_max, B_min,B_max)
#   亮度 49~162（现场实测）
#   A/B 都限制在 ±18 内 -> 只选「中性色」，把高饱和的黄色柜子、蓝色激光排除掉。
#   只给灰度范围时，黄色柜子的灰度也落在 100~150，会被一起选中并抢走。
PAPER_RANGE = (49, 162, -18, 18, -18, 18)
PAPER_ASPECT_MIN = 1.05        # 长宽比下限（A4 竖放 1.414 / 横放 0.707）
PAPER_ASPECT_MAX = 2.00
PAPER_AREA_MIN = 0.010         # 纸面至少占画面 1%
PAPER_AREA_MAX = 0.22          # 实测真纸面约 6~12%，背景白墙能到 28%，用它分开
# 有激光点时，只在光斑周围这个半径内找纸（原图尺度）。
# 打靶时光斑必然落在纸上，用它可以完全排除画面里其它亮目标的干扰。
PAPER_SEARCH_R = 200
# 是否用光斑位置限定找纸范围。关掉就是全图搜索（LAB 判据已能排除彩色干扰，
# 但背景若有别的白色大块仍可能误选）。
USE_SPOT_ANCHOR = True    # 用光斑限定找纸范围：光斑必然在纸上，是最可靠的先验
# 四角指数平滑：新值 = 旧值*ALPHA + 本次*(1-ALPHA)。
# 单帧检测有 1~3 像素噪声，平滑后肉眼几乎看不出跳动。
# 越大越稳但跟随越慢：0.65 在 40fps 下约 0.1 秒收敛。
SMOOTH_ALPHA = 0.65
TAPE_RATIO = 0.0476            # 胶布 10mm / 纸宽 210mm
DARK_RANGE = (0, 60)           # 黑胶布的灰度区间（判"有没有框"用）
RING_RATIO = 0.10              # 检查外围暗框时向外扩多少
MIN_DARK_PER_PERIM = 2.2       # 平均每 1 像素周长至少要有的暗像素数，低了说明没有框

CENTER_PRIOR = False   # 位置先验，先关掉试试全图识别
CENTER_W = 0.45                # 中心区宽度占比（收紧，排除画面四角的误检）
CENTER_H = 0.55                # 中心区高度占比（收紧）

# 黑框在画面里占比过大时，说明与背景粘连，直接排除（见 MAX_BOX_RATIO）

# ============================================================
# 6. 性能（帧率）
# ============================================================
# 锁定后每 N 帧才做一次精定位。静态靶面四点几乎不动，
# 中间帧直接复用上一次结果 —— 这是最省的一刀，实测能省掉一半的
# find_rects 时间（find_rects 是整条链路里最贵的一步）。
REFINE_EVERY = 5    # find_rects 每 N 帧一次（单次 30~40ms，是最大开销；纸不动没必要每帧算）
PAPER_UPDATE_EVERY = 3     # 白纸模式每 N 帧重算一次；转动/移动纸时需要跟上
# 放大显示的上限。之前是直接铺满 1920x1080（157 万像素插值），
# 那是锁定后帧率掉到 10 的主要原因；识别本身只有 464x352（16 万像素）。
ZOOM_MAX_W = 800
ZOOM_MAX_H = 600
# 是否放大显示框内画面。
#   True  = 放大显示（好看、方便对靶，但要插值 48 万像素）
#   False = 直接显示全图（HDMI 下 1:1 直通零拷贝，最省 —— 要极限帧率就关掉）
SHOW_ZOOM = False      # True=锁定后放大 ROI（只看框内）；False=显示全图+标注（看全貌）

# ============================================================
# 7. 串口输出（发给 STM32F103RCT6）
# ============================================================
UART_ENABLE = True
UART_ID = UART.UART2
UART_BAUDRATE = 115200
# 引脚按庐山派 K230 的 40pin 引脚图来：
#   排针第 11 脚 = GPIO05 = UART2_TXD
#   排针第 13 脚 = GPIO06 = UART2_RXD
# 注意别和排针编号搞混 —— fpioa.set_function 传的是 GPIO 编号。
# 课程例程里写 11/12（GPIO11/GPIO12）在排针上没有引出，接不到。
UART_TX_PIN = 5            # GPIO5 -> STM32 USARTx_RX
UART_RX_PIN = 6            # GPIO6 <- STM32 USARTx_TX
SEND_EVERY = 1
# ---- STM32 命令 ----
# STM32 通过同一路 UART 的反向线（K230 GPIO6 <- STM32 PA2）发单字节命令：
#   'S' (0x53) 开始发送    'P' (0x50) 暂停发送
#   'R' (0x52) 软复位：重启 K230（重新执行初始化，约 3~5 秒）
# 上电默认处于「运行」状态，收到 'P' 才停，这样即使命令线没接也能正常工作。
CMD_ENABLE = True
CMD_CHECK_EVERY = 5            # 每 N 帧查一次串口有无命令             # 二进制模式下每 N 帧发一帧
ASCII_EVERY = 5            # 文本模式下每 N 帧发一行（刷太快看不清）

# 发送模式：
#   1 = ASCII 文本 —— 调试用。接 USB-TTL 到电脑，串口助手直接看到数字，
#       不用切 HEX 模式，也不用连 STM32。
#   0 = 25 字节二进制帧 —— 正式模式，发给 STM32（协议见 PROTOCOL.md）。
UART_MODE = 0

# 帧格式见 PROTOCOL.md
FRAME_H0 = 0xAA
FRAME_H1 = 0x55
FRAME_LEN = 34             # 头2 长1 有效1 宽高4 中点4 激光4 spotValid1 四角16 校验1

# ============================================================
# 全局
# ============================================================
sensor = None
uart = None
display_w = 800
display_h = 480
blob_range = (0, 80)       # 找框用的阈值范围（选中的就是框）
dark_range = (80, 255)     # binary() 里置白的范围，剩下的自然变暗 = 框


def build_ranges():
    """
    由 MEASURED_THRESHOLD 推出两个范围：
      blob_range = 找框用（范围内就是这个方框）
      dark_range = binary() 里置白的范围，范围外变暗 → 方框成为唯一的暗块
    """
    global blob_range, dark_range
    lo, hi = MEASURED_THRESHOLD
    if lo > 0:
        other = (0, lo - 1)
    elif hi < 255:
        other = (hi + 1, 255)
    else:
        other = (lo, hi)
    if FRAME_IS_SELECTED:
        blob_range, dark_range = (lo, hi), other
    else:
        blob_range, dark_range = other, (lo, hi)
    print("[range] 找框 =", blob_range, " 二值化置白 =", dark_range)


def log_to_file(msg):
    """脱机运行时没有终端，把关键信息写进 SD 卡，事后可读"""
    if not LOG_ENABLE:
        return
    try:
        with open(LOG_PATH, "a") as f:
            f.write(msg + "\n")
    except BaseException:
        pass


def show_exc(e):
    """
    打印异常。有些 CanMV 固件（如 0.4.0）没有 sys.print_exception，
    直接调用会再抛 AttributeError 把真正的错误盖掉，所以这里做三层兜底。
    """
    try:
        sys.print_exception(e)
        return
    except BaseException:
        pass
    try:
        import traceback
        traceback.print_exception(e)
        return
    except BaseException:
        pass
    print("EXC:", e)


def camera_init():
    global sensor, display_w, display_h

    # ---------- 显示器 ----------
    if DISPLAY_MODE == "HDMI":
        display_w, display_h = 1920, 1080
        Display.init(Display.LT9611, width=display_w, height=display_h, to_ide=TO_IDE)
    elif DISPLAY_MODE == "LCD":
        display_w, display_h = 800, 480
        Display.init(Display.ST7701, width=display_w, height=display_h, to_ide=TO_IDE)
    else:
        # VIRT 用与采集相同的分辨率：1:1 直通，不缩放、不插值，最稳
        display_w, display_h = DETECT_WIDTH, DETECT_HEIGHT
        Display.init(Display.VIRT, width=display_w, height=display_h, fps=30, to_ide=TO_IDE)

    # ---------- 摄像头 ----------
    print("[cam] sensor id=%d" % SENSOR_ID)
    sensor = Sensor(id=SENSOR_ID, width=DETECT_WIDTH, height=DETECT_HEIGHT)
    sensor.reset()
    # 尽量用 sensor 的标准模式常量：自定义宽高未必走原生输出，
    # 可能导致裁剪/异常缩放（1280x720 那次就是这样坏的）。
    try:
        import media.sensor as _ms
        _mode = getattr(_ms, SENSOR_MODE_NAME, None)
        if _mode is not None:
            sensor.set_framesize(_mode, chn=CAM_CHN_ID_0)
            print("[cam] mode = sensor.%s" % SENSOR_MODE_NAME)
        else:
            sensor.set_framesize(width=DETECT_WIDTH, height=DETECT_HEIGHT,
                                 chn=CAM_CHN_ID_0)
            print("[cam] mode = %dx%d (no constant)" % (DETECT_WIDTH, DETECT_HEIGHT))
    except BaseException as e:
        sensor.set_framesize(width=DETECT_WIDTH, height=DETECT_HEIGHT,
                             chn=CAM_CHN_ID_0)
        print("[cam] mode fallback %dx%d: %s" % (DETECT_WIDTH, DETECT_HEIGHT, e))
    sensor.set_pixformat(Sensor.RGB565, chn=CAM_CHN_ID_0)

    # 画面偏暗时把下面两行的注释去掉，改用固定曝光（单位 us）
    # sensor.auto_exposure(False)
    # sensor.exposure(20000)

    MediaManager.init()
    sensor.run()


def camera_deinit():
    global sensor
    if isinstance(sensor, Sensor):
        sensor.stop()
    Display.deinit()
    os.exitpoint(os.EXITPOINT_ENABLE_SLEEP)
    time.sleep_ms(100)
    MediaManager.deinit()


def uart_init():
    """初始化串口（发给 STM32）。失败也不影响视觉部分。"""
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


def uart_deinit():
    global uart
    if uart is not None:
        try:
            uart.deinit()
        except BaseException:
            pass
        uart = None


def send_frame(valid, w, h, pts, spot=None):
    """
    发 34 字节帧：黑框中点 + 激光光斑 + 四个角点（全部绝对图像坐标 u16）。

    帧结构：
      0-1   AA 55
      2     len = 34
      3     valid      黑框是否有效
      4-5   imgW (u16)
      6-7   imgH (u16)
      8-9   cx   (u16)   黑框中点 X
      10-11 cy   (u16)   黑框中点 Y
      12-13 lx   (u16)   激光光斑 X
      14-15 ly   (u16)   激光光斑 Y
      16    spotValid    1 = 检测到光斑
      17-32 P1x P1y P2x P2y P3x P3y P4x P4y   (8 x u16，图像坐标)
      33    sum          前 33 字节之和 & 0xFF

    角点顺序：P1 左下 / P2 右下 / P3 右上 / P4 左上
    """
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
    """
    调试用的纯文本帧，电脑串口助手直接可读（不用 HEX 模式）：
        P1(459,717) P2(1320,717) P3(1328,96) P4(434,101) V1 1920x1080
    未锁定时：
        P1(-,-) P2(-,-) P3(-,-) P4(-,-) V0 1920x1080
    """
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
    s = "%s %s V%d %dx%d%s\r\n" % (cx_s, sp_s, 1 if valid else 0, w, h, p_s)
    try:
        uart.write(s)
        return True
    except BaseException as e:
        print("[uart] ascii write 失败:", e)
        return False


def cl(v, lo, hi):
    """夹取，防止绘制坐标越界（负坐标会让某些固件直接抛异常）"""
    return lo if v < lo else (hi if v > hi else v)


def align16(v):
    """
    K230 的图像宽度必须是 8 的倍数（示例里的 ALIGN_UP(…,16) 就是干这个的），
    否则 copy()/show_image() 会抛 "Image width must be an integral multiple of 8 pixels"。
    这里向下对齐到 16，保证不会超过屏幕尺寸。
    """
    v = int(v)
    if v < 16:
        return 16
    return (v // 16) * 16


def rect_area(pts):
    """四边形面积（鞋带公式）"""
    s = 0.0
    n = len(pts)
    for i in range(n):
        x1, y1 = pts[i]
        x2, y2 = pts[(i + 1) % n]
        s += x1 * y2 - x2 * y1
    return abs(s) * 0.5


def order_pts(pts):
    """
    按题目约定的 P1~P4 排列（见 PDF 图2「测试纸（紫外感光纸）图」）：
        P1 = 左下    P2 = 右下    P3 = 右上    P4 = 左上
    题目要求按 P1 → P2 → P3 → P4 打靶，也就是从左下起逆时针走一圈。

    前提：相机看纸时「纸的上方」朝画面上方（小车静止、姿态自定，
    装机时把相机摆正即可）。若相机倒置，P1/P4、P2/P3 会互换。
    """
    cy = sum(p[1] for p in pts) / 4.0
    top = [p for p in pts if p[1] < cy]
    bottom = [p for p in pts if p[1] >= cy]
    if len(top) == 2 and len(bottom) == 2:
        top = sorted(top, key=lambda p: p[0])        # [左上, 右上]
        bottom = sorted(bottom, key=lambda p: p[0])  # [左下, 右下]
        return [bottom[0], bottom[1], top[1], top[0]]  # P1, P2, P3, P4
    ys = sorted(pts, key=lambda p: p[1])
    top = sorted(ys[:2], key=lambda p: p[0])
    bottom = sorted(ys[2:], key=lambda p: p[0])
    return [bottom[0], bottom[1], top[1], top[0]]


def has_dark_border(gray, b, off_x=0, off_y=0):
    """
    检查一个亮块外围是否被暗框包围。

    真靶纸的纸面外面一定有一圈黑胶布；白墙、亮桌面虽然也亮，但外围没有框。
    判据：外扩一圈后的区域里，暗像素总数 / 周长 >= MIN_DARK_PER_PERIM。
    胶布宽约 14px（1920 尺度），所以真框这个比值应该明显大于 2。
    """
    x, y, w, h = b.x() + off_x, b.y() + off_y, b.w(), b.h()
    pad = int(max(w, h) * RING_RATIO)
    x0 = max(0, x - pad)
    y0 = max(0, y - pad)
    x1 = min(gray.width(), x + w + pad)
    y1 = min(gray.height(), y + h + pad)
    if (x1 - x0) < 30 or (y1 - y0) < 30:
        return False
    sub = gray.copy(roi=(x0, y0, x1 - x0, y1 - y0))
    dark_px = 0
    for db in sub.find_blobs([DARK_RANGE],
                             pixels_threshold=40,
                             area_threshold=40):
        dark_px += db.pixels()
    perim = 2.0 * ((x1 - x0) + (y1 - y0))
    if perim < 1.0:
        return False
    return (dark_px / perim) >= MIN_DARK_PER_PERIM


def find_laser_spot(img):
    """
    找激光光斑，返回 (cx, cy, pixels) 或 None。

    蓝色激光在 LAB 里是「亮 + B 通道偏负」，纸面和黑框都不落在这个区间，
    所以颜色判据比亮度判据可靠得多（纸面反光也是亮的）。
    """
    best = None
    best_px = 0
    try:
        for b in img.find_blobs([SPOT_THRESHOLD],
                                pixels_threshold=SPOT_PIXELS_MIN,
                                area_threshold=SPOT_PIXELS_MIN):
            px = b.pixels()
            # 光斑是小而亮的点，太大的块多半是别的东西
            if b.w() > 40 or b.h() > 40:
                continue
            if px > best_px:
                best_px = px
                best = b
    except BaseException as e:
        if not gotattr_warned[0]:
            gotattr_warned[0] = True
            print("光斑检测异常:", e)
        return None
    if best is None:
        return None
    return (best.cx(), best.cy(), best.pixels())


def find_paper_corners(gray, anchor=None):
    """
    找白纸并直接给出黑框四角，返回 (四点, (x,y,w,h)) 或 (None, None)。

    anchor=(x,y)：原图坐标的锚点（通常是激光光斑）。给了锚点就只在它周围的
    窗口里找纸 —— 打靶时光斑必然在纸上，这样能彻底排除画面里其它亮目标的干扰。
    """

    # 有锚点就裁一个搜索窗口，坐标后面再加回偏移
    win_x = 0
    win_y = 0
    work = gray
    if anchor is not None:
        r = max(20, PAPER_SEARCH_R // COARSE_SCALE)
        ax = anchor[0] // COARSE_SCALE
        ay = anchor[1] // COARSE_SCALE
        x0 = max(0, ax - r)
        y0 = max(0, ay - r)
        x1 = min(gray.width(), ax + r)
        y1 = min(gray.height(), ay + r)
        if (x1 - x0) >= 60 and (y1 - y0) >= 60:
            win_x = x0
            win_y = y0
            work = gray.copy(roi=(x0, y0, x1 - x0, y1 - y0))

    total = float(gray.width() * gray.height())
    # 先做便宜的筛选（尺寸/面积/长宽比），把候选按面积排序；
    # has_dark_border 要再跑一次 find_blobs，是这条链路里最贵的一步，
    # 只对前 2 个候选验证就够，不必每个都验。
    cands = []
    for b in work.find_blobs([PAPER_RANGE],
                             pixels_threshold=int(total * PAPER_AREA_MIN * 0.5),
                             area_threshold=int(total * PAPER_AREA_MIN * 0.5)):
        w = b.w()
        h = b.h()
        if w < 40 or h < 40:
            continue
        area = w * h
        if area < total * PAPER_AREA_MIN or area > total * PAPER_AREA_MAX:
            continue
        asp = max(w, h) / float(min(w, h))
        if asp < PAPER_ASPECT_MIN or asp > PAPER_ASPECT_MAX:
            continue
        cands.append((area, b))
    if not cands:
        return None, None
    cands.sort(key=lambda v: -v[0])

    best = None
    for _area, b in cands[:2]:
        # 必须有黑框包围 —— 白墙虽然也亮，但外围没有胶布
        if has_dark_border(gray, b, win_x, win_y):
            best = b
            break
    if best is None:
        return None, None
    cs = best.min_corners()
    if cs is None or len(cs) != 4:
        return None, None
    pts = [[cs[k][0], cs[k][1]] for k in range(4)]
    cx = sum(p[0] for p in pts) / 4.0
    cy = sum(p[1] for p in pts) / 4.0
    k = 1.0 + TAPE_RATIO * 2.0
    out = [[(cx + (p[0] - cx) * k) * COARSE_SCALE,
            (cy + (p[1] - cy) * k) * COARSE_SCALE] for p in pts]
    off_x = (win_x + best.x()) * COARSE_SCALE
    off_y = (win_y + best.y()) * COARSE_SCALE
    out = [[p[0] + win_x * COARSE_SCALE, p[1] + win_y * COARSE_SCALE] for p in out]
    box = (off_x, off_y, best.w() * COARSE_SCALE, best.h() * COARSE_SCALE)
    return order_pts(out), box


def find_black_box(gray):
    """
    粗定位：在缩小后的灰度图上找靶纸方框。
    返回 (best, rej)：
      best = (x, y, w, h, pixels, density) 通过判据的最大块，或 None
      rej  = 被判据淘汰的最大块 (w, h, pixels, density)，用于诊断，或 None
    """
    best = None
    best_area = 0
    rej = None
    rej_area = 0
    # 中心区域先验：只考虑中心落在中央区域的候选。
    # 四周的暗背景（桌椅、柜子）灰度和黑胶布重叠，阈值分不开，
    # 但位置分得开 —— 靶纸永远在画面中间。
    if CENTER_PRIOR:
        cx_lo = COARSE_W * (0.5 - CENTER_W * 0.5)
        cx_hi = COARSE_W * (0.5 + CENTER_W * 0.5)
        cy_lo = COARSE_H * (0.5 - CENTER_H * 0.5)
        cy_hi = COARSE_H * (0.5 + CENTER_H * 0.5)

    for b in gray.find_blobs([blob_range],
                             pixels_threshold=BLACK_PIXELS_MIN,
                             area_threshold=BLACK_PIXELS_MIN):
        w = b.w()
        h = b.h()
        if w < BOX_SIDE_MIN or h < BOX_SIDE_MIN:
            continue
        if min(w, h) < max(w, h) * ASPECT_MIN:
            continue
        if CENTER_PRIOR:
            bcx = b.x() + w * 0.5
            bcy = b.y() + h * 0.5
            if bcx < cx_lo or bcx > cx_hi or bcy < cy_lo or bcy > cy_hi:
                if w * h > rej_area:
                    rej_area = w * h
                    rej = (w, h, b.pixels(), b.pixels() / float(w * h))
                continue
        px = b.pixels()
        d = px / float(w * h)
        # 框太大：黑框和暗背景粘成一片了（把纸挪到画面中间、让四周有亮背景）
        if w * h > MAX_BOX_RATIO * COARSE_W * COARSE_H:
            if w * h > rej_area:
                rej_area = w * h
                rej = (w, h, px, d)
            continue
        if d < HOLLOW_MIN or d > HOLLOW_MAX:
            if w * h > rej_area:
                rej_area = w * h
                rej = (w, h, px, d)
            continue
        if w * h > best_area:
            best_area = w * h
            best = (b.x(), b.y(), w, h, px, d)
    return best, rej


def dist2(p, q):
    dx = p[0] - q[0]
    dy = p[1] - q[1]
    return dx * dx + dy * dy


def quad_is_valid(pts, sw, sh, ref_pts):
    """
    校验 find_rects 给出的四边形是否可信。四条一起卡：
      1. 四个顶点都落在子图范围内（find_rects 会给跑到图外的点，日志里 y=37 < ROI 起点就是这么来的）
      2. 面积占子图 30%~105%（太小是噪声小块，太大是整幅边界）
      3. 长边/短边 在 1.05~1.95（A4 = 1.414，透视会拉大）
      4. 每个顶点都能在 ref_pts（min_corners 的结果）里找到 25% 长边以内的对应点
    """
    # 1. 范围
    for p in pts:
        if p[0] < -2 or p[0] > sw + 2 or p[1] < -2 or p[1] > sh + 2:
            return False
    # 2. 面积
    a = rect_area(pts)
    sub_area = float(sw * sh)
    if a < 0.30 * sub_area or a > 1.05 * sub_area:
        return False
    # 3. 长宽比
    edges = []
    for i in range(4):
        edges.append(dist2(pts[i], pts[(i + 1) % 4]))
    long_e2 = max(edges)
    short_e2 = min(edges)
    if short_e2 < 1:
        return False
    if long_e2 > 3.8 * short_e2 or long_e2 < 1.1 * short_e2:
        return False
    # 4. 与 min_corners 的顶点距离
    if ref_pts is not None:
        tol2 = (0.25 * 0.25) * long_e2
        for p in pts:
            if min(dist2(p, q) for q in ref_pts) > tol2:
                return False
    return True


def blob_min_corners(gray_sub):
    """框内最大的暗块 → 它的旋转外接矩形四角（子图坐标），找不到返回 None"""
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
    """
    框内精定位，返回 (4 个角点, 用的方法名)，失败返回 (None, None)。

    两条路，先精确后兜底：
      主方案 find_rects：给出贴合梯形的真四边形，精度最高。
                          但它在二值图上容易抓到噪声边，所以用 min_corners
                          的结果当先验做四重校验，不合格就丢掉。
      兜底 min_corners：blob 的旋转外接矩形，永远可用，但透视下
                        斜边贴不住，顶点可能偏 10~20mm，只作退化用。
    """
    x, y, w, h = roi

    long_side = max(w, h)
    s = 1.0 if long_side <= REFINE_MAX_SIDE else REFINE_MAX_SIDE / float(long_side)
    sw = align16(max(16, int(w * s)))
    sh = max(16, int(h * s))

    # 一行完成「裁切 + 缩放」，这就是把识别区域放大到最舒服的尺度
    sub = img.copy(roi=(x, y, w, h), x_size=sw, y_size=sh)
    sub = sub.to_grayscale(copy=True)

    ref = blob_min_corners(sub)

    # ---- 主方案：二值化后 find_rects，用 ref 做校验 ----
    quad = None
    try:
        binimg = sub.copy()
        binimg.binary([dark_range])
        best_area = 0
        for r in binimg.find_rects(threshold=RECT_THRESHOLD):
            pts = r.corners()
            if pts is None or len(pts) != 4:      # 实测偶尔只给 3 个点，必须拦住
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

    # 子图坐标 → 原图坐标
    ix = w / float(sw)
    iy = h / float(sh)
    pts = [[p[0] * ix + x, p[1] * iy + y] for p in quad]
    return order_pts(pts), mode


def capture_picture():
    global sensor

    fps = time.clock()

    locked = False
    lock_source = None
    last_paper = None
    paper_stable = 0
    gotattr_warned = [False]
    spot = None
    running = True          # 是否发送数据（可用 STM32 命令切换）
    roi = None
    corners = None
    hold_corners = None
    box = None
    rej = None
    miss = 0
    last_box = None
    stable = 0
    frame = 0

    while True:
        fps.tick()
        try:
            os.exitpoint()
            img = sensor.snapshot()
            t0 = time.ticks_ms()
            frame += 1
            warm = (frame <= WARMUP_FRAMES)

            # ---------- 命令 ----------
            if CMD_ENABLE and uart is not None and (frame % CMD_CHECK_EVERY == 0):
                try:
                    if uart.any():
                        _c = uart.read(1)
                        if _c:
                            _b = _c[0]
                            if _b == 0x53:              # 'S'
                                if not running:
                                    print("[cmd] START")
                                running = True
                            elif _b == 0x50:            # 'P'
                                if running:
                                    print("[cmd] PAUSE")
                                running = False
                            elif _b == 0x52:            # 'R' 软复位
                                print("[cmd] REBOOT ...")
                                time.sleep_ms(50)
                                import machine
                                machine.reset()
                except BaseException:
                    pass

            # ---------- 0. 激光光斑 ----------
            # 每 2 帧检测一次：光斑位置不会突变，降频省下的时间很可观
            if SPOT_ENABLE and (frame % 2 == 0):
                spot = find_laser_spot(img)
            elif not SPOT_ENABLE:
                spot = None

            # ================= 1. 找框 / 精定位 =================
            if (not locked) and (not warm):
                # 先缩小再灰度，比「整图灰度再缩小」快 4 倍。
                # 注意用 x_size/y_size 指定目标尺寸：CanMV 的 x_scale 是「目标 = 源 × scale」，
                # 写 x_scale=2 会把图放大到 3840x2160，正好反了。
                gray = img.copy(x_size=COARSE_W, y_size=COARSE_H)
                gray = gray.to_grayscale(copy=True)

                # ---- 白纸优先：纸面最亮，比黑框好认得多 ----
                paper_done = False
                if PAPER_FIRST:
                    pc, pb = find_paper_corners(gray, anchor=(spot if USE_SPOT_ANCHOR else None))
                    # 多帧一致性：单帧误检很常见（背景白墙、反光），
                    # 要求连续几帧的框尺寸接近才认
                    if pc is not None and last_paper is not None:
                        d0 = abs(pb[2] - last_paper[0])
                        d1 = abs(pb[3] - last_paper[1])
                        if (d0 > max(8, pb[2] * 0.15) or
                                d1 > max(8, pb[3] * 0.15)):
                            paper_stable = 0
                        else:
                            paper_stable += 1
                    elif pc is not None:
                        paper_stable = 0
                    if pc is not None:
                        last_paper = (pb[2], pb[3])
                    if pc is not None and paper_stable + 1 < NEED_STABLE:
                        paper_done = True          # 先不锁，继续观察
                        pc = None
                    if pc is not None:
                        corners = pc
                        hold_corners = pc
                        roi = pb
                        mode = "paper"
                        locked = True
                        lock_source = "paper"
                        miss = 0
                        paper_done = True
                        ps = [[int(c[0] + 0.5), int(c[1] + 0.5)] for c in pc]
                        print("[lock] paper roi=%s P=%s" % (str(pb), str(ps)))

                if paper_done:
                    box = None
                else:
                    box, rej = find_black_box(gray)

                if (not paper_done) and box is not None:
                    if last_box is not None:
                        ok = True
                        for k in range(4):
                            if abs(box[k] - last_box[k]) > MOVE_TOL:
                                ok = False
                                break
                        stable = stable + 1 if ok else 0
                    last_box = box
                    if stable + 1 >= NEED_STABLE:
                        bx = box[0] * COARSE_SCALE
                        by = box[1] * COARSE_SCALE
                        bw = box[2] * COARSE_SCALE
                        bh = box[3] * COARSE_SCALE
                        pad_x = max(ROI_PAD_MIN * COARSE_SCALE, int(bw * ROI_PAD_RATIO))
                        pad_y = max(ROI_PAD_MIN * COARSE_SCALE, int(bh * ROI_PAD_RATIO))
                        x0 = max(0, bx - pad_x)
                        y0 = max(0, by - pad_y)
                        roi = (x0, y0, min(DETECT_WIDTH - x0, bw + 2 * pad_x),
                               min(DETECT_HEIGHT - y0, bh + 2 * pad_y))
                        locked = True
                        lock_source = "box"
                        miss = 0
                        last_box = None
                        stable = 0
                        hold_corners = None
                        print("[lock] roi =", roi)
                else:
                    last_box = None
                    stable = 0

            if locked and lock_source == "paper":
                # 白纸模式：四角已由纸面直接给出，不需要 ROI 精定位。
                # 每 REFINE_EVERY 帧重算一次（纸不动，没必要每帧算）
                mode = "paper"
                if (hold_corners is None) or (frame % PAPER_UPDATE_EVERY == 0):
                    gray2 = img.copy(x_size=COARSE_W, y_size=COARSE_H)
                    gray2 = gray2.to_grayscale(copy=True)
                    pc, pb = find_paper_corners(gray2, anchor=(spot if USE_SPOT_ANCHOR else None))
                    gray2 = None
                    if pc is not None:
                        # 指数平滑：抑制单帧检测噪声，避免绿框抖动
                        if hold_corners is not None:
                            sm = []
                            for _i in range(4):
                                sm.append([
                                    hold_corners[_i][0] * SMOOTH_ALPHA +
                                    pc[_i][0] * (1.0 - SMOOTH_ALPHA),
                                    hold_corners[_i][1] * SMOOTH_ALPHA +
                                    pc[_i][1] * (1.0 - SMOOTH_ALPHA)])
                            pc = sm
                        corners = pc
                        hold_corners = pc
                        roi = pb
                        miss = 0
                    else:
                        corners = hold_corners
                        miss += 1
                        if miss > LOST_MAX:
                            print("[unlock] paper lost")
                            locked = False
                            lock_source = None
                else:
                    corners = hold_corners

            elif locked:
                # 精定位按 REFINE_EVERY 降频：静态靶面四点几乎不动，
                # 中间帧直接复用上一次结果（find_rects 是整条链路最贵的一步）
                mode = None
                do_refine = (hold_corners is None) or (frame % REFINE_EVERY == 0)
                if do_refine:
                    try:
                        corners, mode = refine_corners(img, roi)
                    except BaseException as e:
                        corners = None
                        if miss == 0:
                            print("refine 异常:", e)
                else:
                    corners = hold_corners
                    mode = "reuse"

                # 多帧一致性：新四点相对上一帧跳变太大（抖动/单帧误检）就沿用上一帧。
                # 白纸模式不做这个判断 —— 纸真的移动时新结果必然与旧值差很多，
                # 一抑制就会永远卡在旧位置（表现为「框不跟随」）。
                if (lock_source != "paper") and corners is not None and hold_corners is not None:
                    span = 0.0
                    for k in range(4):
                        d = math.sqrt(dist2(corners[k], hold_corners[k]))
                        if d > span:
                            span = d
                    avg_edge = 0.0
                    for k in range(4):
                        avg_edge += math.sqrt(dist2(corners[k], corners[(k + 1) % 4]))
                    avg_edge = avg_edge / 4.0
                    if avg_edge > 1 and span > JUMP_RATIO * avg_edge:
                        corners = hold_corners
                        mode = "hold"

                # 校验：框的中心必须靠近光斑。
                # 否则说明上一次锁在了别的亮目标上（背景里换了东西），
                # 光靠锚点搜索窗口纠正不回来，必须解锁重新找。
                if (corners is not None) and (spot is not None):
                    ccx = sum(q[0] for q in corners) / 4.0
                    ccy = sum(q[1] for q in corners) / 4.0
                    dd = math.sqrt((ccx - spot[0]) ** 2 + (ccy - spot[1]) ** 2)
                    if dd > PAPER_SEARCH_R * 1.8:
                        print("[unlock] 离光斑太远 d=%.0f" % dd)
                        locked = False
                        lock_source = None
                        corners = None
                        hold_corners = None
                        roi = None
                        miss = 0
                        last_paper = None
                        paper_stable = 0

                if corners is None:
                    miss += 1
                    if miss > LOST_MAX:
                        print("[unlock] lost")
                        locked = False
                        roi = None
                        corners = None
                        hold_corners = None
                        stable = 0
                else:
                    miss = 0
                    hold_corners = corners

            # ================= 2. 显示 =================
            det = time.ticks_ms() - t0
            if locked:
                if SHOW_ZOOM:
                    # 放大框内画面（好看，但是要插值，比较贵）
                    s = min(ZOOM_MAX_W / float(roi[2]), ZOOM_MAX_H / float(roi[3]),
                            display_w / float(roi[2]), display_h / float(roi[3]))
                    out_w = align16(max(16, int(roi[2] * s)))
                    out_h = max(16, int(roi[3] * s))
                    out = img.copy(roi=roi, x_size=out_w, y_size=out_h)
                    # 用「实际输出尺寸 / ROI 尺寸」换算，避免 16 对齐取整带来偏移
                    sx = out_w / float(roi[2])
                    sy = out_h / float(roi[3])
                    ox = roi[0]
                    oy = roi[1]
                    tag = "zoom x%.2f" % sx
                else:
                    # 不放大：直接显示全图，最省（HDMI 下 1:1 直通，零拷贝）
                    s = min(display_w / float(DETECT_WIDTH),
                            display_h / float(DETECT_HEIGHT))
                    out_w = align16(max(16, int(DETECT_WIDTH * s)))
                    out_h = max(16, int(DETECT_HEIGHT * s))
                    if out_w == DETECT_WIDTH and out_h == DETECT_HEIGHT:
                        out = img
                    else:
                        out = img.copy(x_size=out_w, y_size=out_h)
                    sx = out_w / float(DETECT_WIDTH)
                    sy = out_h / float(DETECT_HEIGHT)
                    ox = 0
                    oy = 0
                    tag = "full"
                    # 标出 ROI 范围，便于确认精定位的工作区域
                    if roi is not None:
                        out.draw_rectangle(
                            cl(int(roi[0] * sx), 1, out_w - 4),
                            cl(int(roi[1] * sy), 1, out_h - 4),
                            cl(int(roi[2] * sx), 4, out_w - 4),
                            cl(int(roi[3] * sy), 4, out_h - 4),
                            color=(255, 0, 255), thickness=2)

                # 四点统一换算到输出图坐标（所有绘制都夹在图内）
                if corners is not None:
                    for i in range(4):
                        px = cl(int((corners[i][0] - ox) * sx), 2, out_w - 3)
                        py = cl(int((corners[i][1] - oy) * sy), 2, out_h - 3)
                        qx = cl(int((corners[(i + 1) % 4][0] - ox) * sx), 2, out_w - 3)
                        qy = cl(int((corners[(i + 1) % 4][1] - oy) * sy), 2, out_h - 3)
                        out.draw_line(px, py, qx, qy, color=(0, 255, 0), thickness=2)
                        out.draw_circle(px, py, 8, color=(255, 0, 0), thickness=2)
                        out.draw_string_advanced(cl(px + 12, 0, out_w - 50),
                                                 cl(py - 30, 0, out_h - 30),
                                                 24, "P" + str(i + 1), color=(255, 255, 0))
                if spot is not None:
                    spx = cl(int((spot[0] - ox) * sx), 2, out_w - 3)
                    spy = cl(int((spot[1] - oy) * sy), 2, out_h - 3)
                    out.draw_circle(spx, spy, 12, color=(0, 255, 255), thickness=3)
                    out.draw_cross(spx, spy, color=(0, 255, 255), size=8, thickness=2)
                out.draw_string_advanced(8, 8, 24,
                                         "%s  det %dms  %s" % (
                                             tag, det,
                                             ("spot(%d,%d)" % (spot[0], spot[1]))
                                             if spot else "no-spot"),
                                         color=(255, 255, 0))
                if SHOW_ENABLE and (frame % SHOW_EVERY == 0):
                    Display.show_image(out, x=(display_w - out_w) // 2,
                                       y=(display_h - out_h) // 2)
                if frame <= 3:
                    print("[show] locked out=%dx%d -> screen %dx%d  %s" % (
                        out_w, out_h, display_w, display_h, tag))
            else:
                # 未锁定：显示全图
                s = min(display_w / float(DETECT_WIDTH), display_h / float(DETECT_HEIGHT))
                out_w = align16(max(16, int(DETECT_WIDTH * s)))
                out_h = max(16, int(DETECT_HEIGHT * s))
                if out_w == DETECT_WIDTH and out_h == DETECT_HEIGHT:
                    out = img
                else:
                    out = img.copy(x_size=out_w, y_size=out_h)
                if box is not None:
                    out.draw_rectangle(cl(int(box[0] * COARSE_SCALE * s), 1, out_w - 4),
                                       cl(int(box[1] * COARSE_SCALE * s), 1, out_h - 4),
                                       cl(int(box[2] * COARSE_SCALE * s), 4, out_w - 4),
                                       cl(int(box[3] * COARSE_SCALE * s), 4, out_h - 4),
                                       color=(255, 255, 0), thickness=3)
                out.draw_string_advanced(8, 8, 28,
                                         "WARMUP %d" % (WARMUP_FRAMES - frame)
                                         if warm else "SEARCH FRAME",
                                         color=(255, 200, 0) if warm else (255, 60, 60))
                if SHOW_ENABLE and (frame % SHOW_EVERY == 0):
                    Display.show_image(out, x=(display_w - out_w) // 2,
                                       y=(display_h - out_h) // 2)
                if frame <= 3:
                    print("[show] search out=%dx%d -> screen %dx%d" % (
                        out_w, out_h, display_w, display_h))

            out = None
            img = None
            if frame % 5 == 0:
                gc.collect()

            # ================= 3. 日志 =================
            if frame == 1 or frame % PRINT_EVERY == 0:
                if locked and corners is not None:
                    ps = [[int(c[0] + 0.5), int(c[1] + 0.5)] for c in corners]
                    print("#%d roi=%s P=%s [%s] fps=%d" % (
                        frame, roi, ps, mode, int(fps.fps())))
                elif locked:
                    print("#%d roi=%s refine fail miss=%d fps=%d" % (
                        frame, roi, miss, int(fps.fps())))
                elif box is not None:
                    print("#%d cand x=%d y=%d w=%d h=%d px=%d density=%.3f fps=%d" % (
                        frame, box[0], box[1], box[2], box[3], box[4], box[5],
                        int(fps.fps())))
                elif rej is not None:
                    print("#%d no pass: w=%d h=%d px=%d density=%.3f fps=%d" % (
                        frame, rej[0], rej[1], rej[2], rej[3], int(fps.fps())))
                    if rej[0] * rej[1] > MAX_BOX_RATIO * COARSE_W * COARSE_H:
                        print("   框太大（占画面 >%d%%）→ 黑框和暗背景粘成一片了：" % (
                            int(MAX_BOX_RATIO * 100)))
                        print("   把靶纸挪到画面中间、四周留出亮背景，或给纸面补光")
                    elif rej[3] > 0.60:
                        print("   density 偏大 → 选中的是纸面/实心块，把 FRAME_IS_SELECTED 改成 True")
                    elif rej[3] < 0.05:
                        print("   density 偏小 → 黑框被割断，把 MEASURED_THRESHOLD 的 lo 调低")
                else:
                    print("#%d no cand rng=%s fps=%d" % (frame, blob_range,
                                                         int(fps.fps())))

            # ================= 4. 串口输出 =================
            if uart is not None:
                ok = (locked and corners is not None)
                if UART_MODE == 0:
                    # 二进制帧：发给 STM32
                    if frame % SEND_EVERY == 0:
                        send_frame(ok, DETECT_WIDTH, DETECT_HEIGHT,
                                   corners if ok else None, spot)
                else:
                    # 文本帧：电脑串口助手直接看
                    if frame % ASCII_EVERY == 0:
                        send_ascii(ok, DETECT_WIDTH, DETECT_HEIGHT,
                                   corners if ok else None, spot)

        except KeyboardInterrupt as e:
            print("user stop: ", e)
            break
        except BaseException as e:
            show_exc(e)
            break


def main():
    os.exitpoint(os.EXITPOINT_ENABLE)
    camera_is_init = False
    try:
        print("camera init")
        log_to_file("==== start ====")
        log_to_file("sensor=%s disp=%s uart=%s log=%s" % (
            SENSOR_MODE_NAME, DISPLAY_MODE,
            "on" if UART_ENABLE else "off", LOG_PATH))
        build_ranges()
        camera_init()
        camera_is_init = True
        uart_init()
        print("camera capture, display = %dx%d" % (display_w, display_h))
        capture_picture()
    except Exception as e:
        show_exc(e)
        log_to_file("EXC: %r" % (e,))
    finally:
        uart_deinit()
        if camera_is_init:
            print("camera deinit")
            camera_deinit()


if __name__ == "__main__":
    main()



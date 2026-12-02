# -*- coding: utf-8 -*-
# 阈值验证 + 定尺寸参数（配合 01_black_frame_roi.py 用）
#
# 结构照 CanMV 官方示例写：
#   resources/examples/09-Color-Tracking/image_histogram_info.py
#   resources/examples/11-Feature-Detection/find_blobs.py
#
# 你已经量到灰度阈值了，这个脚本不再扫描阈值，只做两件事：
#   1. 把那个阈值下的二值图显示出来，肉眼确认黑胶布是不是一个「干净的环」
#      （不是实心块、不是碎成几段）；
#   2. 打印所有候选块的 w/h/pixels/density，并按主程序的判据标 PASS/fail，
#      据此定 BOX_SIDE_MIN / BLACK_PIXELS_MIN / HOLLOW_MIN / HOLLOW_MAX。
#
# 尺度与主程序完全一致（同样缩 COARSE_SCALE 倍），所以数字可以直接抄。
#
# 注意显示用的极向与主程序相反：
#   这里 binary (56,255) 让「黑胶布变白」方便你看；
#   主程序为了让 find_rects 找暗块，用的是 binary (0,55) 让黑胶布变暗。
#   两者等价，只是观看习惯。
import time, os, gc, sys

from media.sensor import *
from media.display import *
from media.media import *

# ============================================================
# 1. 显示模式：与主程序保持一致
# ============================================================
DISPLAY_MODE = "HDMI"      # "HDMI" / "LCD" / "VIRT"

# ============================================================
# 2. 采集参数（必须与 01_black_frame_roi.py 相同）
# ============================================================
DETECT_WIDTH = ALIGN_UP(1920, 16)
DETECT_HEIGHT = 1080
COARSE_SCALE = 2
COARSE_W = ALIGN_UP(DETECT_WIDTH // COARSE_SCALE, 16)
COARSE_H = DETECT_HEIGHT // COARSE_SCALE

# ============================================================
# 3. 你实测的灰度阈值（与主程序一致）
# ============================================================
MEASURED_THRESHOLD = (115, 255)   # 现场自动扫描结果：lo=115 时 den=0.131（比 56 时的 0.083 好 58%）
# 实测二值图里 (56,255) 选中的是纸面/亮背景，黑胶布比它暗（L < 56）
FRAME_IS_SELECTED = False

# ============================================================
# 4. 待标定的判据（默认值已按实测填好，与主程序一致）
# ============================================================
SCAN_PIXELS_MIN = 100      # 这里故意放宽，先看全貌
# ---- 自动扫描阈值 ----
# 理论填充率：A4(210x297) 减去内框(190x277)，环面积占比
#   den = 1 - (190*277)/(210*297) = 0.156
AUTO_SCAN = True               # 启动时自动扫一遍 lo，给出推荐值
SCAN_LO_FROM = 30
SCAN_LO_TO = 140
SCAN_LO_STEP = 5
TARGET_DEN = 0.156             # 黑框的填充率理论值
TARGET_ASPECT = 1.414          # A4 长宽比
SCANNED = False
SCAN_BEST = None               # (lo, w, h, px, den, asp, score)

BOX_SIDE_MIN = 150
BLACK_PIXELS_MIN = 8600
HOLLOW_MIN = 0.058
HOLLOW_MAX = 0.259
ASPECT_MIN = 0.30

REPORT_EVERY = 20          # 每 N 帧打印一次
SCAN_AT_FRAME = 15             # 第几帧开始扫描（等曝光稳定，否则二值图是乱的）
MAX_LIST = 6               # 每次最多列几个块

sensor = None
display_w = 800
display_h = 480
blob_range = (0, 80)
dark_range = (80, 255)


def build_ranges():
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
    print("[range] 黑胶布 =", blob_range, "  背景 =", dark_range)


def show_exc(e):
    """打印异常；有些固件（0.4.0）没有 sys.print_exception，做三层兜底"""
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


RESULT_FILE = "/sdcard/thr_scan.txt"      # 扫描结果 -> SD 卡，PC 端可直接读
REPORT_FILE = "/sdcard/thr_report.txt"     # 最新一帧的检测报告


def save_text(path, text):
    """把内容写到 SD 卡，PC 通过 U 盘盘符直接读取；失败不影响运行"""
    try:
        with open(path, "w") as f:
            f.write(text)
        return True
    except BaseException:
        return False


def align16(v):
    """K230 要求图像宽度是 8 的倍数，统一向下对齐到 16"""
    v = int(v)
    if v < 16:
        return 16
    return (v // 16) * 16


def camera_init():
    global sensor, display_w, display_h

    if DISPLAY_MODE == "HDMI":
        display_w, display_h = 1920, 1080
        Display.init(Display.LT9611, width=display_w, height=display_h, to_ide=True)
    elif DISPLAY_MODE == "LCD":
        display_w, display_h = 800, 480
        Display.init(Display.ST7701, width=display_w, height=display_h, to_ide=True)
    else:
        display_w, display_h = 800, 480
        Display.init(Display.VIRT, width=display_w, height=display_h, to_ide=True)

    sensor = Sensor(width=DETECT_WIDTH, height=DETECT_HEIGHT)
    sensor.reset()
    sensor.set_framesize(width=DETECT_WIDTH, height=DETECT_HEIGHT, chn=CAM_CHN_ID_0)
    sensor.set_pixformat(Sensor.RGB565, chn=CAM_CHN_ID_0)

    # 画面偏暗时打开固定曝光（单位 us）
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


def collect_blobs(gray):
    """把所有够大的小黑胶布块捞出来，按面积从大到小排好"""
    out = []
    for b in gray.find_blobs([blob_range],
                             pixels_threshold=SCAN_PIXELS_MIN,
                             area_threshold=SCAN_PIXELS_MIN):
        w = b.w()
        h = b.h()
        if w < 20 or h < 20:
            continue
        px = b.pixels()
        out.append({"x": b.x(), "y": b.y(), "w": w, "h": h,
                    "px": px, "d": px / float(w * h)})
    # 按「像不像 A4 空心黑框」排序，而不是按面积。
    # 画面里更大的暗色块（阴影、桌沿、别处的黑胶布）经常把真黑框挤到后面，
    # 按面积排会导致程序总是去分析错误的目标。
    out.sort(key=score_blob)
    return out


def score_blob(bl):
    """越小越像 A4 空心黑框"""
    w = bl["w"]
    h = bl["h"]
    d = bl["d"]
    asp = max(w, h) / float(min(w, h))
    return abs(d - TARGET_DEN) * 10.0 + abs(asp - TARGET_ASPECT)


def check(bl):
    """
    按主程序判据判定，返回 (是否通过, 原因)。

    核心只看两项：填充率 den 和长宽比 aspect —— 这两项决定了
    「这是不是一个 A4 大小的空心黑框」。
    尺寸(边长/像素数)只作为提示，不拒绝：纸离远了框会变小，
    用固定门槛去卡会把正确的框也毙掉。
    """
    w, h, d = bl["w"], bl["h"], bl["d"]
    if min(w, h) < max(w, h) * ASPECT_MIN:
        return False, "aspect%.2f" % (max(w, h) / float(min(w, h)))
    if d < HOLLOW_MIN:
        return False, "den=%.3f 太细(碎片)" % d
    if d > HOLLOW_MAX:
        return False, "den=%.3f 实心" % d
    notes = []
    if w < BOX_SIDE_MIN or h < BOX_SIDE_MIN:
        notes.append("边小%d" % min(w, h))
    if bl["px"] < BLACK_PIXELS_MIN:
        notes.append("px%d" % bl["px"])
    if notes:
        return True, "PASS[" + ",".join(notes) + "]"
    return True, "PASS"


def scan_threshold(gray):
    """
    遍历 lo，对每个值算最大 blob 的 den 与长宽比，
    挑最接近理论值(0.156 / 1.414)的那个 —— 这就是该标定出的阈值。
    """
    global SCANNED, SCAN_BEST
    if SCANNED or not AUTO_SCAN:
        return
    SCANNED = True
    lines = []
    def emit(msg=""):
        print(msg)
        lines.append(msg)

    emit("======================================================")
    emit("[扫描] 自动遍历阈值，目标 den=%.3f  aspect=%.3f" % (TARGET_DEN, TARGET_ASPECT))
    emit("  lo |     w    h   |     px |   den | aspect | 偏差")
    emit("-----+--------------+--------+-------+--------+------")
    best = None
    best_score = 1e9
    for lo in range(SCAN_LO_FROM, SCAN_LO_TO + 1, SCAN_LO_STEP):
        binimg = None
        try:
            binimg = gray.copy()
            binimg.binary([(0, lo)])
            # 这个 lo 下，挑「最像 A4 空心框」的那一块，而不是面积最大的。
            # 画面里面积最大的通常是阴影/桌沿这类实心块（den≈1.0），
            # 只取最大块会让扫描一路给干扰打分，最后选出个实心块当答案。
            here = None
            here_score = 1e9
            for b in binimg.find_blobs([(255, 255)],
                                       pixels_threshold=60,
                                       area_threshold=60):
                bw = b.w()
                bh = b.h()
                # 太小的一律不看：噪点、纹理碎块
                if bw < 40 or bh < 40:
                    continue
                px = b.pixels()
                den = px / float(bw * bh)
                asp = max(bw, bh) / float(min(bw, bh))
                score = (abs(den - TARGET_DEN) * 10.0 +
                         abs(asp - TARGET_ASPECT) * 2.0)
                # 尺寸惩罚：越小的框越可能是噪声/纹理，给它加罚分
                if min(bw, bh) < 80:
                    score += 3.0
                if score < here_score:
                    here_score = score
                    here = (lo, bw, bh, px, den, asp, score)
            if here is None:
                emit("%4d |   (无候选块)" % lo)
                continue
            emit("%4d | %5d %4d | %6d | %.3f | %6.3f | %.2f" % (
                lo, here[1], here[2], here[3], here[4], here[5], here[6]))
            if here_score < best_score:
                best_score = here_score
                best = here
        except BaseException as e:
            emit("%4d | 异常 %s" % (lo, e))
        binimg = None
    print("-----+--------------+--------+-------+--------+------")
    SCAN_BEST = best
    if best is not None:
        emit("[推荐] MEASURED_THRESHOLD = (%d, 255)" % best[0])
        emit("       实测 w=%d h=%d px=%d den=%.3f aspect=%.3f" % (
            best[1], best[2], best[3], best[4], best[5]))
        emit("       den 相对理论值偏差 %+.1f%%" % ((best[4] / TARGET_DEN - 1) * 100))
        if abs(best[4] / TARGET_DEN - 1) > 0.25:
            print("       ⚠ 偏差超过 25%：多半是画面里有东西和黑框粘连，")
            print("         检查靶纸四周有没有别的暗色物体/阴影伸进来")
    else:
        emit("[推荐] 一个可用阈值都没有，先检查画面里有没有完整的黑框")
    emit("======================================================")
    save_text(RESULT_FILE, "\n".join(lines))


def print_report(blobs, gray_w, gray_h):
    print("--------------------------------------------------")
    print("[尺度] %dx%d" % (gray_w, gray_h))
    print("[阈值] 黑胶布 =", blob_range)
    if not blobs:
        print("[结果] 这个阈值下一个块都没有。检查：")
        print("       1) 靶纸在画面里吗（占 1/4~1/2）")
        print("       2) 光照是否稳定（打光前后阈值会变）")
        print("       3) MEASURED_THRESHOLD 是否填错")
        print("==================================================")
        return

    print("[候选] 共 %d 个块，按面积排序：" % len(blobs))
    shown = 0
    passed = None
    for bl in blobs:
        ok, why = check(bl)
        if ok and passed is None:
            passed = bl
        shown += 1
        if shown > MAX_LIST:
            continue                      # 继续找，只是不再逐行显示
        print("       w=%3d h=%3d px=%6d den=%.3f  %s" % (
            bl["w"], bl["h"], bl["px"], bl["d"], why))

    if passed is None:
        print("")
        print("[结果] 没有块通过判据，按上面 den 的值判断原因：")
        print("       den 都接近 1   → 选中的是纸面/实心块，把 FRAME_IS_SELECTED 改成 True")
        print("       den 都小于 0.05 → 黑框被割断，把 MEASURED_THRESHOLD 的 lo 调低")
        print("       块太少/太小    → 靶纸离得太远，或画面太暗")
        print("==================================================")
        return

    print("")
    print("======== 抄到 01_black_frame_roi.py 第 3、4 节 ========")
    print("MEASURED_THRESHOLD = %s" % (str(MEASURED_THRESHOLD),))
    print("FRAME_IS_SELECTED = %s" % ("True" if FRAME_IS_SELECTED else "False"))
    print("BOX_SIDE_MIN = %d" % max(20, int(min(passed["w"], passed["h"]) * 0.35)))
    print("BLACK_PIXELS_MIN = %d" % max(150, int(passed["px"] * 0.20)))
    print("HOLLOW_MIN = %.3f" % max(0.02, round(passed["d"] * 0.4, 3)))
    print("HOLLOW_MAX = %.3f" % min(0.50, round(passed["d"] * 1.8, 3)))
    print("（实测 w=%d h=%d pixels=%d density=%.3f）" % (
        passed["w"], passed["h"], passed["px"], passed["d"]))
    print("（尺寸阈值取实测的 35%/20%，靶纸放远检不到时继续调小）")
    print("======================================================")


def capture_picture():
    global sensor

    fps = time.clock()
    frame = 0
    blobs = []
    best = None

    while True:
        fps.tick()
        try:
            os.exitpoint()
            img = sensor.snapshot()

            # 与主程序同一尺度：先缩再灰度。
            # 用 x_size/y_size 指定目标尺寸 —— CanMV 的 x_scale 是「目标 = 源 × scale」，
            # 写 x_scale=2 会把图放大 2 倍（3840x2160），正好反了。
            gray = img.copy(x_size=COARSE_W, y_size=COARSE_H)
            gray = gray.to_grayscale(copy=True)

            if frame == SCAN_AT_FRAME:
                scan_threshold(gray)          # 等画面稳定后再扫

            if frame % REPORT_EVERY == 0:
                blobs = collect_blobs(gray)
                best = None
                for bl in blobs:
                    ok, why = check(bl)
                    if ok:
                        best = bl
                        break
                print_report(blobs, gray.width(), gray.height())

                # 同时把最新一帧的检测结果落盘，PC 端可直接读文件，不用复制粘贴
                rep = ["[尺度] %dx%d  当前 lo=%d" % (gray.width(), gray.height(),
                                                    MEASURED_THRESHOLD[0])]
                for bl in blobs[:MAX_LIST]:
                    _ok, _why = check(bl)
                    rep.append("w=%3d h=%3d px=%6d den=%.3f  %s" % (
                        bl["w"], bl["h"], bl["px"], bl["d"], _why))
                if best is not None:
                    rep.append("PASSED: w=%d h=%d px=%d den=%.3f" % (
                        best["w"], best["h"], best["px"], best["d"]))
                else:
                    rep.append("PASSED: 无")
                    if blobs:
                        rep.append("最像黑框的: w=%d h=%d den=%.3f (score=%.2f)" % (
                            blobs[0]["w"], blobs[0]["h"], blobs[0]["d"],
                            score_blob(blobs[0])))
                save_text(REPORT_FILE, "\n".join(rep))

            # ---------- 显示二值图：白色 = 黑胶布 ----------
            binimg = gray.copy()
            binimg.binary([blob_range])       # 显示用：黑胶布变白，方便核对

            s = min(display_w / float(binimg.width()),
                    display_h / float(binimg.height()))
            out_w = align16(max(16, int(binimg.width() * s)))
            out_h = max(16, int(binimg.height() * s))
            out = binimg.copy(x_size=out_w, y_size=out_h)

            # 把扫描推荐直接画在画面上，免得被终端输出冲掉
            if SCAN_BEST is not None:
                out.draw_string_advanced(
                    8, 8, 26,
                    "推荐 lo=%d  den=%.3f  aspect=%.2f" % (
                        SCAN_BEST[0], SCAN_BEST[4], SCAN_BEST[5]),
                    color=(0, 255, 0))
                out.draw_string_advanced(
                    8, 40, 22,
                    "当前 lo=%d" % MEASURED_THRESHOLD[0],
                    color=(255, 255, 0))
            else:
                out.draw_string_advanced(8, 8, 24, "扫描中...", color=(255, 255, 0))

            if best is not None:
                out.draw_rectangle(int(best["x"] * s), int(best["y"] * s),
                                   max(2, int(best["w"] * s)),
                                   max(2, int(best["h"] * s)),
                                   color=(255, 0, 0), thickness=3)
            out.draw_string_advanced(8, 8, 30, "L %d~%d" % (blob_range[0], blob_range[1]),
                                     color=(255, 255, 0))
            if best is not None:
                out.draw_string_advanced(8, 46, 22,
                                         "w=%d h=%d" % (best["w"], best["h"]),
                                         color=(0, 255, 0))
                out.draw_string_advanced(8, 72, 22,
                                         "px=%d den=%.3f" % (best["px"], best["d"]),
                                         color=(0, 255, 0))
            else:
                out.draw_string_advanced(8, 46, 22, "NO PASS", color=(255, 60, 60))

            Display.show_image(out, x=(display_w - out_w) // 2,
                               y=(display_h - out_h) // 2)

            out = None
            binimg = None
            gray = None
            img = None
            gc.collect()

            frame += 1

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
        print("=== 阈值验证 / 定尺寸参数 ===")
        build_ranges()
        camera_init()
        camera_is_init = True
        capture_picture()
    except Exception as e:
        show_exc(e)
    finally:
        if camera_is_init:
            camera_deinit()


if __name__ == "__main__":
    main()



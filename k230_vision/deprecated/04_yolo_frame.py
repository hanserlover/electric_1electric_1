# -*- coding: utf-8 -*-
# YOLO11n 黑框粗定位 —— 验证脚本
#
# 目的：确认模型在你的场景里能不能稳定框住靶纸，以及整帧耗时多少。
# 这一步只做「粗定位」：检测出一个 bbox（轴对齐矩形），
# 不直接当四点用（旋转 5° 就会偏 25mm，远超 10mm 判据）。
#
# 跑通后再把它接到主程序里，用 bbox 锁 ROI，四角仍交给几何方法精定位。
#
# 模型信息（已用 03_kmodel_probe.py 实测）：
#   输入 [1,3,320,320] uint8
#   输出 [1,5,2100] float32  -> 4+nc=5 => 单类别 nc=1，2100 = 40²+20²+10²
#   KPU 推理 24ms
#
# 前置：
#   1. yolo11n_det_320fk.kmodel 放到 /sdcard/
#   2. 路径对上下面的 KMODEL_PATH
import time, os, gc, sys

import nncase_runtime as nn
import ulab.numpy as np
from media.sensor import *
from media.display import *
from media.media import *

try:
    import aidemo
    HAS_AIDEMO = True
except BaseException as e:
    HAS_AIDEMO = False
    print("!! aidemo 不可用:", e)

# ============================================================
# 1. 配置
# ============================================================
KMODEL_PATH = "/sdcard/yolo11n_det_320fk.kmodel"
LABELS = ["frame"]            # 单类别，训练时叫什么无所谓，只取框
MODEL_W, MODEL_H = 320, 320
AI_W, AI_H = 640, 360         # 给 AI 的通道分辨率（16:9，letterbox 到 320x320）
DET_W, DET_H = 1920, 1080     # 主图分辨率（显示 + 几何）
DISPLAY_MODE = "VIRT"         # "VIRT"（最省内存，IDE 帧缓冲照样能看）/ "HDMI" / "LCD"

CONF_THRESH = 0.35
NMS_THRESH = 0.45
MAX_BOX = 10
PRINT_EVERY = 5

SCRIPT_VERSION = "04-v3  顺序: yolo_init -> camera_init"

# ============================================================
# 全局
# ============================================================
def show_exc(e):
    """0.4.0 固件没有 sys.print_exception，三层兜底，保证真错误能显示出来"""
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


sensor = None
kpu = None
ai2d = None
ai2d_builder = None
ai2d_out = None
display_w = 800
display_h = 480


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
        Display.init(Display.VIRT, width=display_w, height=display_h, fps=60, to_ide=True)

    print("[cam] 1 sensor 创建")
    sensor = Sensor(width=DET_W, height=DET_H, fps=30)
    sensor.reset()

    print("[cam] 2 chn0 %dx%d RGB565" % (DET_W, DET_H))
    sensor.set_framesize(width=DET_W, height=DET_H, chn=CAM_CHN_ID_0)
    sensor.set_pixformat(Sensor.RGB565, chn=CAM_CHN_ID_0)

    print("[cam] 3 chn1 %dx%d RGBP888" % (AI_W, AI_H))
    sensor.set_framesize(width=AI_W, height=AI_H, chn=CAM_CHN_ID_1)
    sensor.set_pixformat(Sensor.RGBP888, chn=CAM_CHN_ID_1)

    print("[cam] 4 MediaManager.init")
    MediaManager.init()
    print("[cam] 5 sensor.run")
    sensor.run()
    print("[cam] 6 done")


def camera_deinit():
    global sensor
    if isinstance(sensor, Sensor):
        sensor.stop()
    Display.deinit()
    os.exitpoint(os.EXITPOINT_ENABLE_SLEEP)
    time.sleep_ms(100)
    MediaManager.deinit()


def letterbox_pad(sw, sh, dw, dh):
    """等比缩放到 (dw,dh) 内，剩下的用 pad 补，返回 pad 参数"""
    scale = min(dw / float(sw), dh / float(sh))
    nw = int(sw * scale)
    nh = int(sh * scale)
    ddx = dw - nw
    ddy = dh - nh
    top = ddy // 2
    bottom = ddy - top
    left = ddx // 2
    right = ddx - left
    return top, bottom, left, right, scale


def yolo_init():
    global kpu, ai2d, ai2d_builder, ai2d_out

    print("[yolo] 1 nn.kpu()")
    kpu = nn.kpu()
    print("[yolo] 2 nn.ai2d()")
    ai2d = nn.ai2d()

    print("[yolo] 3 load_kmodel ...")
    t0 = time.ticks_ms()
    kpu.load_kmodel(KMODEL_PATH)
    t1 = time.ticks_ms()
    print("[yolo] 4 loaded, %d ms" % (t1 - t0))

    ai2d.set_dtype(nn.ai2d_format.NCHW_FMT,
                   nn.ai2d_format.NCHW_FMT,
                   np.uint8, np.uint8)

    top, bottom, left, right, sc = letterbox_pad(AI_W, AI_H, MODEL_W, MODEL_H)
    print("letterbox: pad t=%d b=%d l=%d r=%d  scale=%.3f" % (
        top, bottom, left, right, sc))
    ai2d.set_pad_param(True, [0, 0, 0, 0, top, bottom, left, right],
                       0, [114, 114, 114])
    ai2d.set_resize_param(True, nn.interp_method.tf_bilinear,
                          nn.interp_mode.half_pixel)

    ai2d_builder = ai2d.build([1, 3, AI_H, AI_W], [1, 3, MODEL_H, MODEL_W])
    # ai2d 的输出直接写进 KPU 的输入张量，零拷贝
    ai2d_out = kpu.get_input_tensor(0)


def yolo_run(img_ai):
    """
    img_ai：CHN1 的 RGBP888 图像（planar）
    返回 (boxes, ids, scores)，boxes 是 [x,y,w,h]（DET_W x DET_H 坐标系）
    """
    arr = img_ai.to_numpy_ref()          # [1,3,AI_H,AI_W] uint8，按引用不拷贝
    ai2d_in = nn.from_numpy(arr)
    ai2d_builder.run(ai2d_in, ai2d_out)
    kpu.run()
    out = kpu.get_output_tensor(0).to_numpy()    # [1,5,2100]

    if not HAS_AIDEMO:
        return None, None, None

    # out[0] 是 [5,2100]，transpose 成 [2100,5] 再交给后处理
    res = aidemo.yolov8_det_postprocess(
        out[0].transpose().copy(),
        [AI_H, AI_W],                    # 输入图高宽
        [MODEL_H, MODEL_W],              # 模型输入高宽
        [DET_H, DET_W],                  # 输出坐标系（主图）
        len(LABELS),                     # 类别数 nc=1
        CONF_THRESH, NMS_THRESH, MAX_BOX)
    return res[0], res[1], res[2]


def capture_picture():
    global sensor

    fps = time.clock()
    frame = 0

    while True:
        fps.tick()
        try:
            os.exitpoint()
            img = sensor.snapshot(chn=CAM_CHN_ID_0)     # 显示/几何
            img_ai = sensor.snapshot(chn=CAM_CHN_ID_1)  # AI

            t0 = time.ticks_ms()
            boxes, ids, scores = yolo_run(img_ai)
            t1 = time.ticks_ms()
            infer_ms = t1 - t0

            # ---------- 画检测框 ----------
            n = 0
            if boxes is not None:
                n = len(boxes)
                for i in range(n):
                    x = int(boxes[i][0])
                    y = int(boxes[i][1])
                    w = int(boxes[i][2])
                    h = int(boxes[i][3])
                    if w < 10 or h < 10:
                        continue
                    img.draw_rectangle(x, y, w, h,
                                       color=(255, 0, 0), thickness=4)
                    img.draw_string_advanced(
                        max(0, x), max(0, y - 40), 32,
                        "%s %.2f" % (LABELS[ids[i]], scores[i]),
                        color=(255, 0, 0))

            # ---------- 显示 ----------
            s = min(display_w / float(DET_W), display_h / float(DET_H))
            out_w = ALIGN_UP(max(16, int(DET_W * s)), 16)
            out_h = max(16, int(DET_H * s))
            if out_w == DET_W and out_h == DET_H:
                view = img
            else:
                view = img.copy(x_size=out_w, y_size=out_h)
            view.draw_string_advanced(10, 10, 28,
                                      "yolo det=%d  inf=%dms  fps=%d" % (
                                          n, infer_ms, int(fps.fps())),
                                      color=(0, 255, 0))
            Display.show_image(view, x=(display_w - out_w) // 2,
                               y=(display_h - out_h) // 2)

            view = None
            img = None
            img_ai = None
            gc.collect()

            # ---------- 日志 ----------
            frame += 1
            if frame % PRINT_EVERY == 0 or n > 0:
                if boxes is not None and n > 0:
                    b = boxes[0]
                    print("#%d det=%d best=(%d,%d,%d,%d) conf=%.2f infer=%dms fps=%d" % (
                        frame, n, int(b[0]), int(b[1]), int(b[2]), int(b[3]),
                        scores[0], infer_ms, int(fps.fps())))
                else:
                    print("#%d det=0 infer=%dms fps=%d" % (
                        frame, infer_ms, int(fps.fps())))

        except KeyboardInterrupt as e:
            print("user stop: ", e)
            break
        except BaseException as e:
            show_exc(e)
            break


def main():
    global kpu, ai2d, ai2d_builder, ai2d_out
    os.exitpoint(os.EXITPOINT_ENABLE)
    cam_ok = False
    try:
        print("=== YOLO11n 黑框粗定位验证 ===")
        print("脚本版本:", SCRIPT_VERSION)
        if not HAS_AIDEMO:
            print("!! 没有 aidemo，后处理跑不了，先别继续")
            return
        # 顺序很重要：先把 KPU 模型加载好（此时 media buffer 还没被吃掉），
        # 再初始化相机和显示。反过来会因为内存不足卡死在 load_kmodel。
        yolo_init()
        print("yolo ok")
        camera_init()
        cam_ok = True
        print("camera ok, display=%dx%d" % (display_w, display_h))
        capture_picture()
    except BaseException as e:
        show_exc(e)
    finally:
        try:
            ai2d_out = None
            ai2d_builder = None
            ai2d = None
            kpu = None
            gc.collect()
            nn.shrink_memory_pool()
        except BaseException:
            pass
        if cam_ok:
            camera_deinit()


if __name__ == "__main__":
    main()

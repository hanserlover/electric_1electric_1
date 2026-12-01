# -*- coding: utf-8 -*-
# YOLO11n 黑框粗定位 —— 基于官方 libs 封装
#
# 完全照官方示例写：
#   /sdcard/examples/20-YOLO-Module-Examples/yolo11_det_video.py
#
# 与 04_yolo_frame.py 的区别（重要）：
#   04 是手写 nncase_runtime + nn.ai2d，内存要自己管，实测会卡死在 load_kmodel；
#   这里用板子上现成的 libs/PipeLine + libs/YOLO，
#   sensor、ai2d、KPU 内存都由 PipeLine 统一分配和释放，不会卡死。
#
# 模型实测信息（03_kmodel_probe.py 得到的）：
#   输入 [1,3,320,320] uint8
#   输出 [1,5,2100] -> 4+nc=5 => 单类别 nc=1，2100 = 40²+20²+10²
#   KPU 推理 24ms
#
# 用法：
#   1. 模型已在 /sdcard/yolo11n_det_320fk.kmodel
#   2. 直接运行，看屏幕右上角 det=N inf=xxms fps=xx
#   3. 如果 det 一直是 0，把 CONF_THRESH 降到 0.2

from libs.PipeLine import PipeLine
from libs.YOLO import YOLO11
from libs.Utils import *
import os, gc, time

SCRIPT_VERSION = "05-libs-v1"

# ============================================================
# 配置
# ============================================================
KMODEL_PATH = "/sdcard/yolo11n_det_320fk.kmodel"
LABELS = ["frame"]

MODEL_W, MODEL_H = 320, 320     # 模型输入
AI_W, AI_H = 640, 360           # 给 AI 的图像（16:9）
DISPLAY_MODE = "virt"           # virt 最省内存；要看 HDMI 大屏改 "hdmi"
DISPLAY_SIZE = [800, 480]

CONF_THRESH = 0.35
NMS_THRESH = 0.45
MAX_BOX = 10
PRINT_EVERY = 5


def main():
    print("=== YOLO11n 黑框粗定位（官方 libs 版）===")
    print("版本:", SCRIPT_VERSION)
    print("模型:", KMODEL_PATH)

    # ---------- PipeLine：相机 + 显示 + AI 输入通道 ----------
    pl = PipeLine(rgb888p_size=[AI_W, AI_H],
                  display_mode=DISPLAY_MODE,
                  display_size=DISPLAY_SIZE)
    pl.create()
    ds = pl.get_display_size()
    print("display:", ds)

    # ---------- YOLO11 ----------
    yolo = YOLO11(task_type="detect", mode="video",
                  kmodel_path=KMODEL_PATH,
                  labels=LABELS,
                  rgb888p_size=[AI_W, AI_H],
                  model_input_size=[MODEL_W, MODEL_H],
                  display_size=ds,
                  conf_thresh=CONF_THRESH,
                  nms_thresh=NMS_THRESH,
                  max_boxes_num=MAX_BOX,
                  debug_mode=0)
    yolo.config_preprocess()
    print("yolo ok")

    fps = time.clock()
    frame = 0
    try:
        while True:
            fps.tick()
            os.exitpoint()

            img = pl.get_frame()          # [1,3,AI_H,AI_W] RGBP888
            t0 = time.ticks_ms()
            res = yolo.run(img)           # (boxes, class_ids, scores)
            t1 = time.ticks_ms()
            infer = t1 - t0

            n = 0
            if res:
                n = len(res[0])

            # 画框
            yolo.draw_result(res, pl.osd_img)
            pl.osd_img.draw_string_advanced(
                10, 10, 30,
                "det=%d inf=%dms fps=%d" % (n, infer, int(fps.fps())),
                color=(0, 255, 0))
            pl.show_image()

            # 日志
            frame += 1
            if n > 0:
                b = res[0][0]
                print("#%d det=%d best=(%d,%d,%d,%d) conf=%.2f infer=%dms fps=%d" % (
                    frame, n,
                    int(b[0]), int(b[1]), int(b[2]), int(b[3]),
                    res[2][0], infer, int(fps.fps())))
            elif frame % PRINT_EVERY == 0:
                print("#%d det=0 infer=%dms fps=%d" % (
                    frame, infer, int(fps.fps())))

            gc.collect()

    finally:
        # 正常退出时才释放；卡死时靠断电
        try:
            yolo.deinit()
        except BaseException:
            pass
        try:
            pl.destroy()
        except BaseException:
            pass
        print("deinit done")


if __name__ == "__main__":
    main()

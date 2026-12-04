# -*- coding: utf-8 -*-
"""
K230 (CanMV) 端：黑框(01) OBB 推理示例
配套模型：black_frame_obb.kmodel（输入 uint8 1x3x320x320，输出 1x6x2100）

放在 TF 卡 /sdcard/ 下运行，模型与脚本同目录即可。

输出格式（YOLO11-OBB）：
    out[0, 0:4, i] = cx, cy, w, h   （相对 320x320 输入像素）
    out[0, 4,   i] = 类别 "01" 的分数
    out[0, 5,   i] = 旋转角 angle（弧度）
"""
import os
import math
import time

import nncase_runtime as nn
import ulab.numpy as np
import image
from media.sensor import Sensor, CAM_CHN_ID_0
from media.display import Display
from media.media import MediaManager

# ================= 可调参数 =================
OBB_VERSION = "v19 norm255"
# 用 95 张数据重训的模型（旧的 black_frame_obb.kmodel 仍在 SD 卡上可对比）
KMODEL_PATH = "/sdcard/black_frame_obb_95n.kmodel"
MODEL_SIZE = 320          # 必须与训练/导出时一致
CONF_TH = 0.25
IOU_TH = 0.45
# NMS 是 O(n^2)，候选太多会卡死（MicroPython 上 300 个候选就要算 9 万次）。
# 先按分数取前 MAX_CAND 个再做 NMS。
MAX_CAND = 20
_DBG_ONCE = [0]        # 只打印前几次，避免刷屏
SC_DIAG = {"min": 0.0, "max": 0.0, "sig": 0}   # 置信度范围与是否用了 sigmoid
SENSOR_ID = 2             # 0=CSI0  1=CSI1  2=CSI2

# YOLO11-OBB 三个输出层的 stride
STRIDES = (8, 16, 32)


LOG_PATH = "/sdcard/obb_debug.txt"


def logf(msg):
    """同时打印并写 SD 卡：终端输出会被刷掉，文件不会"""
    print(msg)
    try:
        with open(LOG_PATH, "a") as f:
            f.write(msg + "\n")
    except BaseException:
        pass


def sigmoid(x):
    return 1.0 / (1.0 + math.exp(-x))


def _bbox_of(pts):
    """四点 -> 轴对齐包围盒 (x1,y1,x2,y2)，只算一次后面复用"""
    x0 = x1 = pts[0][0]
    y0 = y1 = pts[0][1]
    for k in range(1, 4):
        px = pts[k][0]
        py = pts[k][1]
        if px < x0:
            x0 = px
        elif px > x1:
            x1 = px
        if py < y0:
            y0 = py
        elif py > y1:
            y1 = py
    return (x0, y0, x1, y1)


def _iou_bb(a, b):
    """两个轴对齐框的 IoU。不用 min/max/生成器——MicroPython 上那类调用很慢。"""
    x1 = a[0] if a[0] > b[0] else b[0]
    y1 = a[1] if a[1] > b[1] else b[1]
    x2 = a[2] if a[2] < b[2] else b[2]
    y2 = a[3] if a[3] < b[3] else b[3]
    iw = x2 - x1
    ih = y2 - y1
    if iw <= 0 or ih <= 0:
        return 0.0
    inter = iw * ih
    aa = (a[2] - a[0]) * (a[3] - a[1])
    ab = (b[2] - b[0]) * (b[3] - b[1])
    u = aa + ab - inter
    if u <= 0:
        return 0.0
    return inter / u


def nms_rotated(boxes, scores, iou_th):
    """旋转框 NMS（用轴对齐包围盒近似）。

    先把每个框的 bbox 预计算一次，之后只做纯数值比较 ——
    原来每次比较都现算四个点的 min/max（还是生成器表达式），
    在 MicroPython 上慢到能把程序卡死。
    """
    n = len(scores)
    bbs = [_bbox_of(boxes[i]) for i in range(n)]
    order = sorted(range(n), key=lambda i: -scores[i])
    keep = []
    while order:
        i = order.pop(0)
        keep.append(i)
        bi = bbs[i]
        rest = []
        for j in order:
            if _iou_bb(bi, bbs[j]) <= iou_th:
                rest.append(j)
        order = rest
    return keep


def rbox_to_points(cx, cy, w, h, ang):
    """xywhr -> 四个角点（与原图一致的图像坐标系）"""
    cos_a, sin_a = math.cos(ang), math.sin(ang)
    hw, hh = w / 2.0, h / 2.0
    dx = (cos_a * hw, -sin_a * hh)
    dy = (sin_a * hw, cos_a * hh)
    return [
        (cx - dx[0] - dy[0], cy - dx[1] - dy[1]),
        (cx + dx[0] - dy[0], cy + dx[1] - dy[1]),
        (cx + dx[0] + dy[0], cy + dx[1] + dy[1]),
        (cx - dx[0] + dy[0], cy - dx[1] + dy[1]),
    ]


def letterbox_params(w, h, dst):
    r = min(dst / h, dst / w)
    nw, nh = int(round(w * r)), int(round(h * r))
    return r, (dst - nw) // 2, (dst - nh) // 2, nw, nh


def decode(outputs, ratio, pad_x, pad_y):
    boxes, scores = [], []
    # outputs: list of 3 tensors, 每个形状 (1, 6, A)
    for k, out in enumerate(outputs):
        # 关键提速：ulab 数组逐元素索引非常慢（每次都要做对象转换），
        # 先 tolist() 一次性转成 Python 列表，后面纯 list 访问快一个量级。
        try:
            arr = out.tolist()
        except BaseException:
            arr = np.array(out).tolist()
        blk = arr[0]                    # [6][na]
        xs = blk[0]
        ys = blk[1]
        ws = blk[2]
        hs = blk[3]
        cs = blk[4]
        angs = blk[5]
        na = len(cs)
        # 自适应判断：模型输出的第 5 个通道到底是概率还是 logits。
        #   概率  : 全部落在 0~1，直接用
        #   logits: 出现负数或 >1，必须先 sigmoid
        # 不同训练/导出设置会不一样，写死某一种必然踩坑。
        _mx = max(cs)
        _mn = min(cs)
        _need_sig = (_mx > 1.0) or (_mn < 0.0)
        SC_DIAG["min"] = _mn
        SC_DIAG["max"] = _mx
        SC_DIAG["sig"] = 1 if _need_sig else 0

        for i in range(na):
            _raw = float(cs[i])
            sc = sigmoid(_raw) if _need_sig else _raw
            if sc < CONF_TH:
                continue
            cx = float(xs[i])
            cy = float(ys[i])
            bw = float(ws[i])
            bh = float(hs[i])
            ang = float(angs[i])
            # 反 letterbox 回原图坐标
            cx = (cx - pad_x) / ratio
            cy = (cy - pad_y) / ratio
            bw /= ratio
            bh /= ratio
            boxes.append(rbox_to_points(cx, cy, bw, bh, ang))
            scores.append(sc)
    if not boxes:
        return []
    n_raw = len(boxes)
    # 按分数取前 MAX_CAND 个再做 NMS，否则 O(n^2) 会把程序卡死
    if n_raw > MAX_CAND:
        order = sorted(range(n_raw), key=lambda i: -scores[i])[:MAX_CAND]
        boxes = [boxes[i] for i in order]
        scores = [scores[i] for i in order]
    keep = nms_rotated(boxes, scores, IOU_TH)
    return [(boxes[i], scores[i]) for i in keep]


def main():
    print("=== OBB 推理测试 ===")
    print("版本:", OBB_VERSION)
    try:
        open(LOG_PATH, "w").close()
    except BaseException:
        pass
    print("模型:", KMODEL_PATH)
    print("[cam] sensor id=%d" % SENSOR_ID)
    sensor = Sensor(id=SENSOR_ID)
    sensor.reset()
    # 用 VGA 640x480（标准 4:3）；800x480 是 5:3 非标准，部分 sensor 切不过去
    sensor.set_framesize(width=640, height=480, chn=CAM_CHN_ID_0)
    sensor.set_pixformat(Sensor.RGB565, chn=CAM_CHN_ID_0)
    Display.init(Display.ST7701, width=800, height=480, to_ide=True)
    MediaManager.init()

    # ---------- 顺序很重要 ----------
    # 先把 KPU 模型加载好，再启动 sensor。
    # 反过来（sensor.run 之后再 load_kmodel）会因为 media buffer 已经把内存
    # 吃掉，KPU 拿不到连续内存而卡死在 load_kmodel（04 版就是这么挂的）。
    print("[kpu] load_kmodel ...")
    kpu = nn.kpu()
    kpu.load_kmodel(KMODEL_PATH)
    print("[kpu] model loaded")

    print("[cam] sensor.run ...")
    sensor.run()
    print("[cam] running")
    # 等 sensor 稳定出帧，否则第一次 snapshot 可能阻塞
    time.sleep_ms(300)

    clock = time.clock()

    frame = 0
    try:
        while True:
            clock.tick()
            img = sensor.snapshot(chn=CAM_CHN_ID_0)
            if frame < 3:
                print("[cam] frame %d: %dx%d" % (frame, img.width(), img.height()))
            frame += 1
            w, h = img.width(), img.height()            # --- 预处理（letterbox 到 320x320，RGB888，NHWC uint8）---
            # 注意：必须用 RGB888（3 字节/像素），RGB565 是 2 字节/像素，
            # 320*320*2 = 204800 无法 reshape 成 (1,320,320,3) = 307200。
            r, px, py, nw, nh = letterbox_params(w, h, MODEL_SIZE)
            if frame <= 2:
                print("[dbg] letterbox r=%.4f pad=(%d,%d) size=(%d,%d)" % (
                    r, px, py, nw, nh))
            # 关键：用 RGBP888（planar 布局：先全部 R、再全部 G、再全部 B）
            # 它的内存顺序天生就是 CHW，正好对应模型要的 1x3x320x320（NCHW）。
            # 之前用 RGB888（交错 RGBRGB...）喂成 NHWC，模型算出来全是垃圾，
            # 表现为「检出一堆密集小框」。
            dst = image.Image(MODEL_SIZE, MODEL_SIZE, image.RGBP888)
            # 先铺灰底：letterbox 的空白区应该是 114 灰
            try:
                dst.draw_rectangle(0, 0, MODEL_SIZE, MODEL_SIZE,
                                   color=(114, 114, 114), fill=True)
            except BaseException:
                pass
            # draw_image 参数是 (image, x, y, x_scale, y_scale, roi)，
            # x_scale 语义是「目标 = 源 × scale」
            dst.draw_image(img, px, py, x_scale=r, y_scale=r)
            if frame <= 2:
                print("[dbg] draw_image ok, dst=%dx%d" % (dst.width(), dst.height()))
            # 把喂给模型的那张图存下来，直接看颜色/内容对不对
            if frame == 3:
                try:
                    _jpg = dst.compress(quality=88)
                    _f = open("/sdcard/obb_input.jpg", "wb")
                    _f.write(_jpg)
                    _f.close()
                    logf("[dbg] 模型输入已存 /sdcard/obb_input.jpg (len=%d)" % len(_jpg))
                except BaseException as _se:
                    logf("[dbg] 存图失败: %r" % (_se,))

            buf = dst.bytearray()          # 320*320*3 = 307200
            if frame <= 2:
                print("[dbg] buf len=%d (expect %d)" % (
                    len(buf), MODEL_SIZE * MODEL_SIZE * 3))
            # RGBP888 是 planar，直接按 NCHW 解释
            tensor = nn.from_numpy(
                np.frombuffer(buf, dtype=np.uint8).reshape(
                    (1, 3, MODEL_SIZE, MODEL_SIZE)))
            if frame <= 2:
                print("[dbg] tensor ok")
            kpu.set_input_tensor(0, tensor)
            if frame <= 2:
                print("[dbg] set_input_tensor ok")
            kpu.run()
            if frame <= 2:
                print("[dbg] kpu.run ok")
            outs = []
            for i in range(kpu.outputs_size()):
                o = kpu.get_output_tensor(i)
                outs.append(o.to_numpy() if hasattr(o, "to_numpy") else o)

            if frame <= 2:
                print("[dbg] outs shapes:", [getattr(o, "shape", "?") for o in outs])
                # 在 decode 之前直接抽样打印原始输出，即使 decode 卡住也能看到数值。
                # 重点判断 cx/cy/w/h 是归一化(0~1)还是像素(0~320)。
                try:
                    _a = outs[0].tolist()
                    _blk = _a[0]
                    _n = len(_blk[4])
                    logf("[raw] n=%d  (抽样)" % _n)
                    _step = _n // 8 if _n > 8 else 1
                    _i = 0
                    while _i < _n:
                        logf("[raw] i=%4d cx=%7.3f cy=%7.3f w=%7.3f h=%7.3f sc=%7.3f ang=%7.3f" % (
                            _i, _blk[0][_i], _blk[1][_i], _blk[2][_i],
                            _blk[3][_i], _blk[4][_i], _blk[5][_i]))
                        _i += _step
                except BaseException as _re:
                    print("[raw] 抽样失败:", repr(_re))
            _t = time.ticks_ms()
            dets = decode(outs, r, px, py)
            if frame <= 2:
                logf("[dbg] decode -> %d dets in %d ms" % (
                    len(dets), time.ticks_ms() - _t))
            for pts, sc in dets:
                for i in range(4):
                    x1, y1 = pts[i]
                    x2, y2 = pts[(i + 1) % 4]
                    img.draw_line(int(x1), int(y1), int(x2), int(y2),
                                  color=(255, 0, 0), thickness=3)
            img.draw_string_advanced(0, 0, 28, "n=%d %.1ffps" % (len(dets), clock.fps()),
                                     color=(255, 0, 0))
            if frame <= 5:
                img.draw_string_advanced(0, 34, 20, OBB_VERSION[:34],
                                         color=(255, 255, 0))
                img.draw_string_advanced(
                    0, 58, 18,
                    "sc %.2f..%.2f %s" % (SC_DIAG["min"], SC_DIAG["max"],
                                          "sig" if SC_DIAG["sig"] else "raw"),
                    color=(255, 255, 0))
            Display.show_image(img)
    except BaseException as _e:
        # 把真正的异常打出来，不要被下面的清理代码盖掉
        print("\n==== LOOP EXC ====")
        print(repr(_e))
        try:
            import sys as _sys
            _sys.print_exception(_e)
        except BaseException:
            pass
    finally:
        # 清理一律容错：kpu 没有 deinit() 方法，各版本 API 也不一样
        for _name, _fn in (
                ("kpu.deinit", lambda: kpu.deinit()),
                ("kpu.del", lambda: None),
                ("sensor.stop", lambda: sensor.stop()),
                ("Display.deinit", lambda: Display.deinit()),
                ("MediaManager.deinit", lambda: MediaManager.deinit()),
        ):
            try:
                _fn()
            except BaseException as _ce:
                print("[cleanup] %s 跳过: %r" % (_name, _ce))
        print("cleanup done")


if __name__ == "__main__":
    main()

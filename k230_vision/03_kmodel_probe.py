# -*- coding: utf-8 -*-
# kmodel 探针：量出模型能不能加载、输入输出是什么形状、KPU 推理要多久
#
# 不依赖板子上的 libs，只用固件内建的 nncase_runtime。
#
# 用法：
#   1. 把 yolo11n_det_320fk.kmodel 拷到 K230 的 /sdcard/ 下
#      （CanMV IDE 左侧文件树拖进去，或用读卡器）
#   2. 改下面的 KMODEL_PATH 对上路径
#   3. 运行，把串口输出整段发我
#
# 我要从输出里确认三件事：
#   - 输入 shape（是不是 [1,3,320,320]）
#   - 输出 shape（从倒数第二维能算出类别数 nc：4+nc）
#   - 单次推理耗时（决定 YOLO 这条路值不值得走）

import time
import gc

import nncase_runtime as nn
import ulab.numpy as np

# ============================================================
KMODEL_PATH = "/sdcard/yolo11n_det_320fk.kmodel"
INPUT_W = 320              # 文件名里的 320，先按这个试
INPUT_H = 320
RUN_TIMES = 5              # 测速跑几次取平均
# ============================================================


def main():
    print("=== kmodel 探针 ===")
    print("路径:", KMODEL_PATH)

    kpu = nn.kpu()

    t0 = time.ticks_ms()
    kpu.load_kmodel(KMODEL_PATH)
    t1 = time.ticks_ms()
    print("load_kmodel 耗时: %d ms" % (t1 - t0))

    # ---------- 模型输入 ----------
    print("")
    print("=== 模型输入 ===")
    n_in = kpu.inputs_size()
    print("输入个数:", n_in)
    for i in range(n_in):
        try:
            print("  in[%d]: %s" % (i, kpu.inputs_desc(i)))
        except BaseException as e:
            print("  in[%d]: desc 读取失败 %s" % (i, e))

    # ---------- 模型输出 ----------
    print("")
    print("=== 模型输出 ===")
    n_out = kpu.outputs_size()
    print("输出个数:", n_out)
    for i in range(n_out):
        try:
            print("  out[%d]: %s" % (i, kpu.outputs_desc(i)))
        except BaseException as e:
            print("  out[%d]: desc 读取失败 %s" % (i, e))

    # ---------- 喂一张中灰图，跑一次 ----------
    print("")
    print("=== 推理测试（输入 %dx%d，中灰 128）===" % (INPUT_W, INPUT_H))
    data = np.ones((1, 3, INPUT_H, INPUT_W), dtype=np.uint8) * 128

    try:
        kpu.set_input_tensor(0, nn.from_numpy(data))
        t0 = time.ticks_ms()
        kpu.run()
        t1 = time.ticks_ms()
        print("首次推理: %d ms（含预热）" % (t1 - t0))
    except BaseException as e:
        print("推理失败:", e)
        print("很可能是输入 shape 不对，把上面的 inputs_desc 发我，我按实际尺寸改")
        del kpu
        gc.collect()
        nn.shrink_memory_pool()
        return

    # ---------- 测速 ----------
    t0 = time.ticks_ms()
    for _ in range(RUN_TIMES):
        kpu.set_input_tensor(0, nn.from_numpy(data))
        kpu.run()
    t1 = time.ticks_ms()
    print("平均推理耗时: %.1f ms  （KPU 部分，不含预处理/后处理）" % (
        (t1 - t0) / float(RUN_TIMES)))

    # ---------- 输出形状 ----------
    print("")
    print("=== 输出张量 ===")
    for i in range(n_out):
        try:
            out = kpu.get_output_tensor(i).to_numpy()
            print("  out[%d] shape=%s dtype=%s" % (i, out.shape, out.dtype))
            # YOLO 检测头通常是 [1, 4+nc, N]，从倒数第二维反推类别数
            shp = out.shape
            if len(shp) == 3 and shp[2] < shp[1]:
                nc = shp[1] - 4
                print("        -> 按 [1, 4+nc, N] 推断：类别数 nc = %d，候选框 N = %d" % (
                    nc, shp[2]))
            elif len(shp) == 3 and shp[2] > shp[1]:
                nc = shp[2] - 4
                print("        -> 按 [1, N, 4+nc] 推断：类别数 nc = %d，候选框 N = %d" % (
                    nc, shp[1]))
            out = None
        except BaseException as e:
            print("  out[%d] 读取失败: %s" % (i, e))

    gc.collect()
    del kpu
    gc.collect()
    nn.shrink_memory_pool()
    print("")
    print("=== 探针结束 ===")
    print("把以上整段发我，我据此写 YOLO 粗定位 + 几何精定位的版本")


if __name__ == "__main__":
    main()

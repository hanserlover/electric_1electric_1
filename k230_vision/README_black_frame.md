# 黑框（类别 `01`）检测 —— 标注 / 训练 / K230 部署

## 1. 标注

原始图片：

| 目录 | 数量 | 分辨率 | 说明 |
|---|---|---|---|
| `zhaop/fangkuang/fangkuang` | 20 | 1920x1080 (bmp) | 靶纸/黑框，桌面场景 |
| `zhaop/fangkuang/xy` | 32 | 1920x1080 (jpg) | 手持靶纸，窗台场景 |
| `zhaop/trian` | 35 | 800x480 (jpg) | K230 实拍（含俯视/斜视/楼梯场景） |

标注格式 **YOLO-OBB（四点，归一化）**，每张图片同目录下生成同名 `.txt`：

```
0 x1 y1 x2 y2 x3 y3 x4 y4
```

* `0`：类别 id（`classes.txt` 中类别名为 `01`）
* 四点按顺时针排列，起点为左上角
* 四个点是**黑框外沿**的四个角，允许梯形/透视，区别于轴对齐 bbox

共 87 张，全部完成标注（87/87）。

标注由脚本自动完成（暗色孔洞 / 高亮白面 → 四边形拟合 → 沿法线量框厚 → 平移到黑框外沿），
再逐张人工核对修正，其中 3 张（`xy12`、`trian 00007`、`trian 00012`）在
`tools/final_labels.py` 的 `OVERRIDE` 里指定了正确候选。

## 2. 数据集

```
k230_vision/dataset
├── images/train (70)   images/val (17)
├── labels/train (70)   labels/val (17)
└── data.yaml           names: {0: "01"}
```

## 3. 训练

```powershell
D:\Python313\python.exe train_obb.py 100 320
```

* 模型：`yolo11n-obb`（Ultralytics 8.4.112）
* 输入：320x320，CPU 训练
* 增强：旋转 ±15°、水平翻转、mosaic 0.3（最后 15 epoch 关闭）、HSV
* 输出：`runs/black_frame_obb/weights/best.pt`

## 4. 导出 ONNX / kmodel

```powershell
# 只导出 ONNX
D:\Python313\python.exe export_kmodel.py --skip-kmodel
# 导出 ONNX + kmodel
D:\Python313\python.exe export_kmodel.py --imgsz 320 --calib 16
```

产物：

* `models/black_frame_obb.onnx` —— 输入 `[1,3,320,320]` uint8，输出 `[1,6,2100]`
* `models/black_frame_obb.kmodel` —— K230 可直接加载

输出通道含义（YOLO11-OBB）：

| 通道 | 含义 |
|---|---|
| 0-3 | cx, cy, w, h（相对 320x320 输入像素） |
| 4 | 类别 `01` 的分数（sigmoid 后） |
| 5 | 旋转角 angle（弧度） |

2100 = 40x40 + 20x20 + 10x10（3 个 stride 的 anchor 总数）。

### 环境要求

```
pip install ultralytics onnx nncase
# Windows 另需（版本必须与 nncase 一致）：
# https://github.com/kendryte/nncase/releases 下载 nncase_kpu-<ver>-py2.py3-none-win_amd64.whl
```

本机验证可用组合：`nncase 2.11.0` + `nncase_kpu 2.11.0`（Python 3.13, Windows）。

> 坑：`PTQTensorOptions.set_tensor_data()` 的校准数据要传 **5 维** `(1,1,3,320,320)`，
> 即 `[[data[i][None]] for i in range(N)]`；传 4 维会报
> `Feed Value Is Invalid, need u8[1,3,320,320] but get u8[3,320,320]`。

> 版本匹配：kmodel 与板端 CanMV 固件里的 nncase runtime 版本必须一致。
> 若板子固件较老（如 v1.2.x 对应 nncase 2.8/2.9），需用对应版本重新编译，
> 或升级 CanMV 固件到支持 2.11 runtime 的版本。

## 5. K230 端推理

`k230_obb_infer.py`：CSI0 摄像头 → 320x320 letterbox → kmodel → OBB 解码 → 画四点框。

要点：

* 输入张量 `uint8 (1, 320, 320, 3)`（nncase 的 `from_numpy` 按 NHWC 喂）
* 后处理：对 3 个输出层逐 anchor 取 `cx,cy,w,h,score,angle`
* 分数做 sigmoid，坐标按 letterbox 比例还原到原图

## 6. 文件清单

```
k230_vision/
├── dataset/                     # 训练数据集
├── train_obb.py                 # 训练脚本
├── export_kmodel.py             # ONNX / kmodel 导出
├── k230_obb_infer.py            # K230 板端推理示例
├── runs/black_frame_obb/        # 训练输出
└── models/                      # onnx / kmodel
```

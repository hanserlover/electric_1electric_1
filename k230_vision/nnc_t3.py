import os, glob, sys, numpy as np, cv2
import nncase
mode = sys.argv[1] if len(sys.argv) > 1 else "a"
onnx_path = r"E:\electical_1\k230_vision\models\_tmp_last.onnx"
img_dir = r"E:\electical_1\k230_vision\dataset\images\train"
IMGSZ = 320
def letterbox(p, imgsz):
    img = cv2.imdecode(np.fromfile(p, np.uint8), cv2.IMREAD_COLOR)
    h, w = img.shape[:2]; r = min(imgsz/h, imgsz/w)
    nw, nh = int(round(w*r)), int(round(h*r))
    c = np.zeros((imgsz, imgsz, 3), np.uint8)
    dx, dy = (imgsz-nw)//2, (imgsz-nh)//2
    c[dy:dy+nh, dx:dx+nw] = cv2.resize(img, (nw, nh))
    return cv2.cvtColor(c, cv2.COLOR_BGR2RGB).transpose(2,0,1)[None]
files = sorted(glob.glob(os.path.join(img_dir, "*")))
files = [f for f in files if os.path.splitext(f)[1].lower() in (".jpg",".jpeg",".bmp",".png")][:16]
data = np.concatenate([letterbox(f, IMGSZ) for f in files], axis=0).astype(np.uint8)

co = nncase.CompileOptions()
co.target = "k230"; co.preprocess = True; co.swapRB = False
co.input_shape = [1,3,IMGSZ,IMGSZ]; co.input_type = "uint8"
co.input_layout = "NCHW"; co.output_layout = "NCHW"
co.mean = [0,0,0]; co.std = [1,1,1]; co.input_range = [0,255]
c = nncase.Compiler(co)
c.import_onnx(open(onnx_path,"rb").read(), nncase.ImportOptions())
ptq = nncase.PTQTensorOptions()
ptq.samples_count = data.shape[0]
if mode == "a":
    arrs = [data[i] for i in range(data.shape[0])]          # (1,3,H,W)
elif mode == "b":
    arrs = [[data[i]] for i in range(data.shape[0])]        # [[ (1,3,H,W) ]]
elif mode == "c":
    arrs = [[data[i][0]] for i in range(data.shape[0])]     # [[ (3,H,W) ]]
else:
    arrs = [data]
print(mode, "样本数", len(arrs))
if mode == "a":
    ptq.set_tensor_data([[a] for a in arrs])
else:
    ptq.set_tensor_data(arrs)
c.use_ptq(ptq)
c.compile()
km = c.gencode_tobytes()
p = rf"E:\electical_1\k230_vision\models\_tmp_{mode}.kmodel"
open(p,"wb").write(km)
print("KMODEL OK", mode, len(km))

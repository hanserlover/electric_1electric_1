import os, glob, numpy as np, cv2, traceback
import nncase

onnx_path = r"E:\electical_1\k230_vision\models\_tmp_last.onnx"
img_dir = r"E:\electical_1\k230_vision\dataset\images\train"
IMGSZ = 320
log = open(r"E:\electical_1\_work\nncase_log.txt", "w", encoding="utf-8")

def letterbox(p, imgsz):
    img = cv2.imdecode(np.fromfile(p, np.uint8), cv2.IMREAD_COLOR)
    h, w = img.shape[:2]
    r = min(imgsz/h, imgsz/w); nw, nh = int(round(w*r)), int(round(h*r))
    c = np.zeros((imgsz, imgsz, 3), np.uint8)
    dx, dy = (imgsz-nw)//2, (imgsz-nh)//2
    c[dy:dy+nh, dx:dx+nw] = cv2.resize(img, (nw, nh))
    return cv2.cvtColor(c, cv2.COLOR_BGR2RGB).transpose(2,0,1)[None]

files = sorted(glob.glob(os.path.join(img_dir, "*")))
files = [f for f in files if os.path.splitext(f)[1].lower() in (".jpg",".jpeg",".bmp",".png")][:16]
data = np.concatenate([letterbox(f, IMGSZ) for f in files], axis=0).astype(np.uint8)

def try_compile(tag, preprocess, itype, mean, std, rng, use_ptq):
    co = nncase.CompileOptions()
    co.target = "k230"
    co.preprocess = preprocess
    co.swapRB = False
    co.input_shape = [1,3,IMGSZ,IMGSZ]
    co.input_type = itype
    co.input_layout = "NCHW"
    co.output_layout = "NCHW"
    co.mean = mean
    co.std = std
    co.input_range = rng
    c = nncase.Compiler(co)
    c.import_onnx(open(onnx_path,"rb").read(), nncase.ImportOptions())
    if use_ptq:
        ptq = nncase.PTQTensorOptions()
        ptq.samples_count = data.shape[0]
        ptq.set_tensor_data([data])
        c.use_ptq(ptq)
    c.compile()
    km = c.gencode_tobytes()
    p = rf"E:\electical_1\k230_vision\models\_tmp_{tag}.kmodel"
    open(p,"wb").write(km)
    return p, len(km)

attempts = [
    ("q_pre",  True,  "uint8", [0,0,0], [1,1,1], [0,255], True),
    ("q_nopre", False, "uint8", [0,0,0], [1,1,1], [0,255], True),
    ("f32",    True,  "float32", [0,0,0], [1,1,1], [0,1], False),
]
for tag, pre, itype, mean, std, rng, use_ptq in attempts:
    try:
        p, n = try_compile(tag, pre, itype, mean, std, rng, use_ptq)
        log.write(f"OK {tag}: {p} {n}\n")
    except Exception as e:
        log.write(f"FAIL {tag}: {e}\n")
        log.write(traceback.format_exc()[:1500] + "\n")
log.close()
print("done")

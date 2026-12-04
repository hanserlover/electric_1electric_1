p=r"E:\electical_1\k230_vision\export_kmodel.py"
s=open(p,encoding="utf-8").read()
s=s.replace('    print("[NNCASE]", nncase.__version__)',
            '    print("[NNCASE] loaded:", nncase.__file__)')
s=s.replace('    onnx_path = ONNX_OUT if args.skip_onnx else export_onnx(args.imgsz)',
            '    onnx_path = ONNX_OUT if args.skip_onnx else export_onnx(args.imgsz)\n'
            '    if args.skip_onnx:\n'
            '        onnx_path = ONNX_OUT\n'
            '    print("[ONNX]", onnx_path)')
open(p,"w",encoding="utf-8").write(s)
print("ok")

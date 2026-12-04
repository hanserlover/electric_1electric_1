p=r"E:\electical_1\k230_vision\export_kmodel.py"
s=open(p,encoding="utf-8").read()
s=s.replace('    compile_options.quant_type = getattr(nncase.QuantType, "Uint8", 0)\n','')
open(p,"w",encoding="utf-8").write(s)
print("removed quant_type")

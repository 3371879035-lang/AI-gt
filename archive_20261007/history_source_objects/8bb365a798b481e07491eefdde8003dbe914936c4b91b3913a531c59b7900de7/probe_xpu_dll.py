import struct,json,ctypes,os
from pathlib import Path
root=Path(r"D:\AI+钢铁\research\gpu_transition_20261003\xpu_packages")
def imports(path):
    with path.open("rb") as f:
        def at(pos,count): f.seek(pos);return f.read(count)
        pe=struct.unpack("<I",at(0x3c,4))[0]
        header=at(pe,24)
        count=struct.unpack_from("<H",header,6)[0]
        size=struct.unpack_from("<H",header,20)[0]
        optional=at(pe+24,size)
        magic=struct.unpack_from("<H",optional)[0]
        data_dir=112 if magic==0x20b else 96
        irva,isz=struct.unpack_from("<II",optional,data_dir+8)
        sections=[]
        for i in range(count):
            s=at(pe+24+size+40*i,40)
            virtual_size,vrva,rawsize,rawpos=struct.unpack_from("<IIII",s,8)
            sections.append((vrva,max(virtual_size,rawsize),rawpos))
        def rvaoff(rva):
            for v,n,p in sections:
                if v<=rva<v+n:return p+rva-v
            return rva
        result=[]
        pos=rvaoff(irva)
        for i in range(1000):
            desc=at(pos+20*i,20)
            if not any(desc):break
            name_rva=struct.unpack_from("<I",desc,12)[0]
            raw=at(rvaoff(name_rva),512).split(b"\0")[0]
            result.append(raw.decode("ascii","replace"))
        return result
for path in [root/"torch"/"lib"/"c10_xpu.dll",root/"Library"/"bin"/"sycl8.dll",root/"torch"/"lib"/"torch_xpu.dll"]:
    print(json.dumps({"file":str(path),"imports":imports(path)}))
dirs=sorted({p.parent for p in root.rglob("*.dll")},key=str)
handles=[os.add_dll_directory(str(p)) for p in dirs]
os.environ["PATH"]=";".join(str(p) for p in dirs)+";"+os.environ["PATH"]
for name in ["sycl8.dll","ur_loader.dll","mkl_sycl_blas.5.dll","c10.dll","c10_xpu.dll"]:
    paths=list(root.rglob(name))
    for p in paths[:1]:
        try:
            lib=ctypes.WinDLL(str(p))
            print(json.dumps({"load":str(p),"okay":True,"handle":lib._handle}))
        except Exception as e:
            print(json.dumps({"load":str(p),"okay":False,"error":str(e)}))


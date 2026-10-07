import urllib.request, os, time
u="https://huggingface.co/Prior-Labs/tabpfn_3_5/resolve/main/tabpfn-v3.5-20260909.safetensors"
dst=r"Z:\models\tabpfn-v3.5-20260909.safetensors"
if os.path.exists(dst) and os.path.getsize(dst)>1e6: print("exists",os.path.getsize(dst))
else:
    t0=time.time(); urllib.request.urlretrieve(u,dst); print("downloaded %.1f MB in %.0fs"%(os.path.getsize(dst)/1e6,time.time()-t0))
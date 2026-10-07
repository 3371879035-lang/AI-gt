import urllib.request, os, time
base="https://huggingface.co/Prior-Labs/tabpfn_2_5/resolve/main/"
files=["tabpfn-v2.5-regressor-v2.5_default.ckpt","tabpfn-v2.5-regressor-v2.5_real.ckpt"]
for f in files:
    dst=r"Z:\models\%s"%f
    if os.path.exists(dst) and os.path.getsize(dst)>1_000_000: print("exists",f,os.path.getsize(dst)); continue
    t0=time.time()
    try:
        urllib.request.urlretrieve(base+f, dst)
        print("downloaded %s  %.1f MB in %.0fs"%(f, os.path.getsize(dst)/1e6, time.time()-t0), flush=True)
    except Exception as e:
        print("FAIL",f,type(e).__name__,str(e)[:200], flush=True)
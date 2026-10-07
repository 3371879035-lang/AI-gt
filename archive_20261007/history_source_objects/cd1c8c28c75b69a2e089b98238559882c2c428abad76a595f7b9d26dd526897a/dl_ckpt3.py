import urllib.request, os, time
fs=["tabpfn-v2.5-regressor-v2.5_small-samples.ckpt","tabpfn-v2.5-regressor-v2.5_variant.ckpt","tabpfn-v2.5-regressor-v2.5_real-variant.ckpt"]
for f in fs:
    dst=r"Z:\models\%s"%f
    if os.path.exists(dst) and os.path.getsize(dst)>1_000_000: print("exists",f,flush=True); continue
    t0=time.time()
    try:
        urllib.request.urlretrieve("https://huggingface.co/Prior-Labs/tabpfn_2_5/resolve/main/"+f, dst)
        print("downloaded %s %.1f MB %.0fs"%(f,os.path.getsize(dst)/1e6,time.time()-t0),flush=True)
    except Exception as e: print("FAIL",f,type(e).__name__,str(e)[:150],flush=True)
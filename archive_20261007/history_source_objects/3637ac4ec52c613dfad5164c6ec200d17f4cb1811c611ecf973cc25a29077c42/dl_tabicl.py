import urllib.request, os, time
urls={
 "tabicl-regressor-v2-20260212.ckpt":"https://huggingface.co/jingang/TabICL/resolve/main/tabicl-regressor-v2-20260212.ckpt",
}
for f,u in urls.items():
    dst=r"Z:\models\%s"%f
    if os.path.exists(dst) and os.path.getsize(dst)>1_000_000: print("exists",f); continue
    t0=time.time()
    try:
        urllib.request.urlretrieve(u,dst); print("downloaded %s %.1f MB in %.0fs"%(f,os.path.getsize(dst)/1e6,time.time()-t0),flush=True)
    except Exception as e: print("FAIL",f,type(e).__name__,str(e)[:200],flush=True)
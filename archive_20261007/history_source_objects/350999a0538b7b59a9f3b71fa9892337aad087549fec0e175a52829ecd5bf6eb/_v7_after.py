import subprocess,time,sys
log=r"Z:\research\dream_rsi_v7\run.log"
def done():
    try: return "DONE" in open(log,encoding="utf-8",errors="ignore").read()
    except Exception: return False
t0=time.time()
while time.time()-t0<2000:
    if done(): break
    time.sleep(15)
print("engine done after %.0fs -> clean holdout"%(time.time()-t0),flush=True)
subprocess.run([sys.executable,"-X","utf8","-B",r"Z:\driver\v7_holdout.py"],check=False)
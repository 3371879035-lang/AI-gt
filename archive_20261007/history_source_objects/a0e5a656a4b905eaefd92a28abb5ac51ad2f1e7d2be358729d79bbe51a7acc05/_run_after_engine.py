import subprocess, time, os, sys
log=r"Z:\research\dream_rsi_v3\run34.log"
def done():
    try: return "TOP:" in open(log,encoding="utf-8",errors="ignore").read()
    except Exception: return False
t0=time.time()
while time.time()-t0<2700:
    if done(): break
    time.sleep(20)
print("engine finished after %.0fs, running holdout" % (time.time()-t0), flush=True)
subprocess.run([sys.executable,"-X","utf8","-B",r"Z:\driver\dream_holdout.py"],check=False)
print("HOLDOUT DONE", flush=True)
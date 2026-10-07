import sys, torch, numpy, platform
print("py", sys.version.split()[0], "| torch", torch.__version__, "| cuda", torch.cuda.is_available(), "| numpy", numpy.__version__)
if torch.cuda.is_available():
    print("gpu", torch.cuda.get_device_name(0), "| cc", torch.cuda.get_device_capability(0))
import zipfile, os
src="/root/autodl-tmp/GPU_KIT.zip"; dst="/root/autodl-tmp/kit"
if os.path.exists(src):
    zipfile.ZipFile(src).extractall(dst); print("extracted ->", dst)
print("files:", os.listdir("/root/autodl-tmp")[:10])
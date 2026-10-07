from pathlib import Path
p=Path('/home/ubuntu/gpu_training_20261003_full.tar.gz')
chunk=64*1024*1024
n=0
with p.open('rb') as src:
    while True:
        b=src.read(chunk)
        if not b: break
        Path(f'/home/ubuntu/gpu_full_chunk_{n:03d}').write_bytes(b)
        n+=1
print(n)

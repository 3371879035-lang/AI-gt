import os
os.environ['STRICT_WORKERS']='8'
os.environ['STRICT_THREADS']='2'
from runner import run

def main():
    for d in range(3):
        run(f'caps/dev{d}.npz', f'runs/dev{d}', segments=4, steps=120)

if __name__ == '__main__':
    main()

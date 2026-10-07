from pathlib import Path
from runner import run

ROOT = Path(__file__).resolve().parent

if __name__ == '__main__':
    for d in range(3):
        run(ROOT / 'caps' / f'dev{d}.npz', ROOT / 'runs' / f'dev{d}', segments=4)

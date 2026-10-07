import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parent/'code'))
import assemble
print('result.csv written at', assemble.assemble(sys.argv[1] if len(sys.argv) > 1 else None))

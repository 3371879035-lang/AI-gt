from pathlib import Path
import ast
src = Path(r'Z:/driver/overnight_z.py').read_text(encoding='utf-8')
src = src.replace('Z:/research/overnight_20260929_new', 'Z:/research/overnight_a2')
src = src.replace('SEEDS = [260931, 260932, 260935, 260936, 260937, 260938]', 'SEEDS = [260941, 260942, 260945, 260946, 260947, 260948]')
src = src.replace('[260931, 260932, 260933, 260934]', '[260941, 260942, 260943, 260944]')
src = src.replace('STOP_T5_qiufangguo', 'STOP_A2')
Path(r'Z:/research/overnight_a2').mkdir(parents=True, exist_ok=True)
ast.parse(src)
Path(r'Z:/driver/overnight_a2.py').write_text(src, encoding='utf-8')
print('A2 driver written; syntax OK;', len(src), 'chars')

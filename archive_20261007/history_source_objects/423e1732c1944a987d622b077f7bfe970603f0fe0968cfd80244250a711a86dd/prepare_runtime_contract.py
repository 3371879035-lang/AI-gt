from pathlib import Path
import ast
O=Path(__file__).resolve().parent;H=O/'adapter';F=O.parent/'frozen_latent_pool_4625761bb856/adapter';s=(F/'test_execution_mutex_real.py').read_text(encoding='utf-8-sig')
s=s.replace('import os,sys,pathlib,json,time,subprocess,hashlib,ctypes,importlib.util,uuid','import os,sys,pathlib,json,time,subprocess,hashlib,ctypes,importlib.util,uuid\nfor key in ("OMP_NUM_THREADS","MKL_NUM_THREADS","OPENBLAS_NUM_THREADS","NUMEXPR_NUM_THREADS"):os.environ[key]="1"')
s=s.replace('def command(mode,root):return', '''def command(mode,root):
    import psutil
    logical=os.cpu_count();busy=psutil.cpu_percent(interval=.15)/100*logical
    if busy+1>min(20,logical-2):raise RuntimeError('Owned stdlib child admission CPU reserve2')
    return''')
s=s.replace("owned_children_natural_exit=True,foreign_process_mutations=0", "owned_children_natural_exit=True,foreign_process_mutations=0,training_launches=0,stdlib_test_children=4")
ast.parse(s);(H/'test_execution_mutex_real.py').write_text(s,encoding='utf-8')
print('Prepared owned finite stdlib-only mutex lifecycle test, no model/helper launch.')

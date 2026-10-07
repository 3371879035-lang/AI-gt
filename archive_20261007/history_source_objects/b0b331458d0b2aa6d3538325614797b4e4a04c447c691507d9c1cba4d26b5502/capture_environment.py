from pathlib import Path
import importlib,json,platform,subprocess,sys,time
ROOT=Path(__file__).resolve().parent
mods={n:importlib.import_module(n) for n in ['torch','numpy','scipy','pandas','sklearn','catboost','joblib','pytest']}
locations={n:str(Path(m.__file__).resolve()) for n,m in mods.items()}
prefix=(ROOT/'venv').resolve()
assert all(Path(p).is_relative_to(prefix) for p in locations.values()),locations
assert mods['torch'].__version__=='2.11.0+cpu'
assert not mods['torch'].cuda.is_available()
freeze=subprocess.run([sys.executable,'-m','pip','freeze'],capture_output=True,text=True,encoding='utf-8',errors='replace')
check=subprocess.run([sys.executable,'-m','pip','check'],capture_output=True,text=True,encoding='utf-8',errors='replace')
assert freeze.returncode==check.returncode==0,(freeze.stderr,check.stdout,check.stderr)
(ROOT/'evidence'/'pip_freeze.txt').write_text(freeze.stdout,encoding='utf-8')
(ROOT/'logs'/'pip_check.log').write_text(check.stdout+check.stderr,encoding='utf-8')
d={'python':platform.python_version(),'executable':sys.executable,'prefix':sys.prefix,
   'base_prefix':sys.base_prefix,'new_venv':Path(sys.prefix).resolve()==prefix,
   'pyvenv_cfg':(ROOT/'venv'/'pyvenv.cfg').read_text('utf-8'),
   'torch':mods['torch'].__version__,'cuda_available':mods['torch'].cuda.is_available(),
   'versions':{n:getattr(m,'__version__','unknown') for n,m in mods.items()},
   'module_locations':locations,'all_modules_from_new_venv':True,'pip_check_passed':True,
   'captured_at':time.time(),'dependency_installation':'Fresh venv; requirements installed; official CPU wheel reinstalled from pip download cache'}
(ROOT/'evidence'/'runtime_environment.json').write_text(json.dumps(d,ensure_ascii=False,indent=2),encoding='utf-8')
print(json.dumps({k:d[k] for k in ['python','new_venv','torch','cuda_available','versions','pip_check_passed']},ensure_ascii=False,indent=2))

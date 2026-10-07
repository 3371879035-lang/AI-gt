from pathlib import Path
p=Path(r"Z:\GPU_KIT\integrated.py"); t=p.read_text(encoding="utf-8")
t=t.replace("""        base=rng.choice(top)[1] if top else {'feat':'+all','model':'cat','cfg':{'n':700}}
        s=dict(base)""","""        base=rng.choice(top)[1] if top else {'feat':'+all','model':'cat','cfg':{'n':700}}
        if not isinstance(base,dict) or 'model' not in base or 'feat' not in base:
            base={'feat':'+all','model':'cat','cfg':{'n':700}}
        s=dict(base)""")
p.write_text(t,encoding="utf-8"); import ast; ast.parse(t); print("guard added for legacy replay configs")
from pathlib import Path
p = Path(r'X:\work\repro\overnight.py')
t = p.read_text(encoding='utf-8')
old = """    if tag == 'base' and seed in SEEDS_OLD:
        p = REPO/f'work/agent_dream_20260927_v4/evidence/r19b/{fold}/jobs/champion_expert_{seed}/prediction.npz'
        with np.load(p) as z: t = z['raw'][:,1]
        np.savez_compressed(f, time=t); return t
    return None"""
new = """    if tag == 'base' and seed in SEEDS_OLD:
        p = REPO/f'work/agent_dream_20260927_v4/evidence/r19b/{fold}/jobs/champion_expert_{seed}/prediction.npz'
        if p.exists():
            with np.load(p) as z: t = z['raw'][:,1]
            np.savez_compressed(f, time=t); return t
        # no sealed mirror for this fold (dev2): fall through and refit (bit-exact on this machine)
    return None"""
assert old in t, 'pattern not found'
p.write_text(t.replace(old, new), encoding='utf-8')
print('fallback patched')

"""One-time read-only source import; future workers use only isolated copies.

No fitted models, old prediction caches, raw rows, or source-directory writes.
"""
from pathlib import Path
import hashlib
import shutil
import runner

ROOT = Path(__file__).resolve().parent
OLD = Path(r'D:\AI+钢铁\research\overnight_20260930')
OLD_PROTOCOL = Path(r'D:\AI+钢铁\research\overnight_20261001\baseline_protocol.py')


def prepare():
    copied = []
    def copy(source, destination):
        destination.parent.mkdir(parents=True, exist_ok=True)
        raw = source.read_bytes()
        if destination.exists() and destination.read_bytes() != raw: raise ValueError('Existing import differs')
        if not destination.exists(): destination.write_bytes(raw)
        copied.append({'relative': destination.relative_to(ROOT).as_posix(), 'sha256': hashlib.sha256(raw).hexdigest()})
    canonical = ROOT/'parent_engine/canonical'
    for name in ('canonical_parent.py', 'legacy_parent_protocol.py'):
        copy(OLD/name, canonical/name)
    source = OLD/'canonical_source'
    manifest = runner.read(source/'SOURCE_MANIFEST.json')
    for name, digest in manifest.items():
        if Path(name).is_absolute() or '..' in Path(name).parts: raise ValueError('Unsafe source manifest')
        if runner.sha(source/name) != digest: raise ValueError('Canonical source digest changed')
        if Path(name).suffix not in ('.py', '.json'): raise ValueError('Fitted artifacts forbidden in source import')
        copy(source/name, canonical/'canonical_source'/name)
    copy(source/'SOURCE_MANIFEST.json', canonical/'canonical_source/SOURCE_MANIFEST.json')
    done = runner.read(ROOT/'artifacts/W07b_baseline_dev0/DONE.json')
    recipe = done['source_contract']['w07_recipe']
    w07 = ROOT/'parent_engine/w07'
    w07_source = Path(r'D:\AI+钢铁\research\five_candidates_20260930\source\distribution.py')
    if runner.sha(w07_source) != recipe['source_sha256']: raise ValueError('W07 source digest changed')
    copy(w07_source, w07/'source/distribution.py')
    runner.save(w07/'W07_RECIPE.json', recipe)
    raw = OLD_PROTOCOL.read_text('utf-8')
    old_paths = 'REPO = HERE.parents[1]\nOLD = REPO / "research/overnight_20260930"\nDATA = OLD / "data"\nCACHE = HERE / "cache"\nFIVE = REPO / "research/five_candidates_20260930"'
    new_paths = 'REPO = HERE.parent.parent\nOLD = HERE / "parent_engine/canonical"\nDATA = HERE / "data"\nCACHE = HERE / "cache"\nFIVE = HERE / "parent_engine/w07"'
    if raw.count(old_paths) != 1: raise ValueError('Protocol path patch does not match')
    raw = raw.replace(old_paths, new_paths)
    start = raw.index('def w07_recipe():')
    end = raw.index('\n\ndef source_contract(', start)
    replacement = '''def w07_recipe():
    recipe = read(FIVE/"W07_RECIPE.json")
    members = recipe["members"]
    if len(members) != 19 or len({(m["tag"], m["seed"]) for m in members}) != 19:
        raise ValueError("Expected 19 unique W07b members")
    if len(recipe["jobs"]) != 13 or any(j["module"] != "distribution.py" for j in recipe["jobs"].values()):
        raise ValueError("W07 source contract changed")
    if sha(FIVE/"source/distribution.py") != recipe["source_sha256"]:
        raise ValueError("W07 source checksum mismatch")
    if recipe.get("full_training_calibration_reused") is not False:
        raise ValueError("Full-data calibration forbidden")
    return recipe
'''
    raw = raw[:start]+replacement+raw[end:]
    (ROOT/'baseline_protocol.py').write_text(raw, 'utf-8')
    runner.save(ROOT/'PARENT_ENGINE_IMPORT.json', {'time': runner.now().isoformat(), 'files': copied,
        'protocol_import_sha256': runner.sha(OLD_PROTOCOL), 'isolated_protocol_sha256': runner.sha(ROOT/'baseline_protocol.py'),
        'protocol_edits': ['paths relocated to isolated root', 'explicit recorded recipe replaces historical file path lookup'],
        'fitted_models_or_cache_imported': False, 'old_directories_modified': False})
    print({'source_files': len(copied), 'fitted_artifacts_imported': False})


if __name__ == '__main__': prepare()

from pathlib import Path, PurePosixPath
import argparse, csv, hashlib, io, json, os, shutil, zipfile

ROOT = Path(__file__).resolve().parent
BASE = Path(r'D:\AI+钢铁5\复赛提交文档')
TEAM = 'AIC-2026-53177580-求放过-复赛-张一涵'
MAIN = 'AIC-2026-53177580-求放过-复赛-作品材料.zip'
PARAMS = 'AIC-2026-53177580-训练好的模型参数文件.zip'
CODEZIP = 'AIC-2026-53177580-可复现训练脚本及推理代码.zip'
README = 'AIC-2026-53177580-README.md'
PDF = 'AIC-2026-53177580-技术方案.pdf'
RESULTS = 'AIC-2026-53177580-赛题结果文档'
STAGE = ROOT / 'staging' / TEAM
EXPECT_CSV = 'bab16175ba0dc8e921c55b65537e17e66aaf0c144f77b51f935f4cab51c0eb28'
EXPECT_RESULT_ZIP = 'a0ce055e2491d85ee1b7bc9029e36401bda9f284b4ee566b9a651da2c1deca1c'
OLD_MAIN = '89f4828190374ad3be4ea8f7aab0c00e8607839ce7a1a7a81cd3711e99db0d3c'
EXPECTED_INNER = {PARAMS: '42b5670be68822103e5cb8b546444c295e79d46d9a09acff24192071abd16ab8',
                  CODEZIP: 'e9064a55c1a78255a9b9ffc063b6e25b31079253bdfcf622cb7bbf26228ec7c2'}

def sha(data):
    return hashlib.sha256(data).hexdigest()

def digest(path):
    return sha(Path(path).read_bytes())

def dump(name, obj):
    (ROOT / 'evidence' / name).write_text(json.dumps(obj, ensure_ascii=False, indent=2) + '\n', 'utf-8')

def zmap(source):
    with zipfile.ZipFile(source) as z:
        assert z.testzip() is None
        files = [x for x in z.namelist() if not x.endswith('/')]
        assert len(files) == len(set(files))
        assert all(x.startswith(TEAM + '/') for x in files)
        for name in files:
            p = PurePosixPath(name)
            assert not p.is_absolute() and '..' not in p.parts and '\\' not in name
            assert p.suffix.lower() not in {'.doc', '.docx', '.tex'}
        return {x.removeprefix(TEAM + '/'): sha(z.read(x)) for x in files}

def stage_map():
    return {p.relative_to(STAGE).as_posix(): digest(p) for p in sorted(STAGE.rglob('*')) if p.is_file()}

def assert_original_results():
    assert digest(STAGE / RESULTS / 'result.csv') == EXPECT_CSV
    rzip = STAGE / RESULTS / '求放过_bf_tap_predict_round2.zip'
    assert digest(rzip) == EXPECT_RESULT_ZIP
    with zipfile.ZipFile(rzip) as z:
        assert z.testzip() is None and z.namelist() == ['result.csv']
        assert sha(z.read('result.csv')) == EXPECT_CSV
    rows = list(csv.DictReader(io.StringIO((STAGE / RESULTS / 'result.csv').read_text('utf-8-sig'))))
    assert len(rows) == 322

def pack():
    assert digest(BASE / MAIN) == OLD_MAIN, 'Live previous main archive changed; re-audit before publishing.'
    expected_files = {README, PDF, PARAMS, CODEZIP,
                      RESULTS + '/result.csv', RESULTS + '/求放过_bf_tap_predict_round2.zip'}
    contents = stage_map()
    assert set(contents) == expected_files
    assert_original_results()
    split = []
    for name in (PARAMS, CODEZIP):
        assert digest(STAGE / name) == EXPECTED_INNER[name]
        split.append(zmap(STAGE / name))
    params, source = split
    assert len(params) == 238 and len(source) == 131 and not set(params) & set(source)
    assert sum(Path(n).suffix.lower() in {'.pt', '.joblib'} for n in params) == 229
    assert not any(Path(n).suffix.lower() in {'.pt', '.joblib'} for n in source)
    assert not any(Path(n).suffix.lower() in {'.py', '.npy', '.npz'} for n in params)
    with zipfile.ZipFile(BASE / MAIN) as old:
        assert old.testzip() is None
        previous = {n.removeprefix(TEAM + '/'): sha(old.read(n)) for n in old.namelist()
                    if n.startswith(TEAM + '/AIC-2026-53177580-算法代码/') or
                    n.startswith(TEAM + '/AIC-2026-53177580-模型文件与运行环境/')}
    assert params | source == previous, 'Nested archives do not preserve previous code/model tree.'
    out = ROOT / MAIN
    assert not out.exists(), 'Archive already frozen; do not silently overwrite it.'
    with zipfile.ZipFile(out, 'w', compression=zipfile.ZIP_DEFLATED, compresslevel=9) as z:
        for p in sorted(STAGE.rglob('*')):
            if p.is_file():
                # The two ZIP files are already compressed; storing avoids redundant recompression.
                kind = zipfile.ZIP_STORED if p.suffix.lower() == '.zip' else zipfile.ZIP_DEFLATED
                z.write(p, TEAM + '/' + p.relative_to(STAGE).as_posix(), compress_type=kind)
    assert zmap(out) == contents
    record = {'passed': True, 'main_path': str(out), 'main_sha256': digest(out),
              'main_bytes': out.stat().st_size, 'outer_file_count': len(contents),
              'outer_file_manifest': contents, 'unchanged_inner_archives': EXPECTED_INNER,
              'unchanged_code_model_files': len(previous), 'parameter_files': 229,
              'original_result_csv_sha256': EXPECT_CSV, 'original_result_zip_sha256': EXPECT_RESULT_ZIP,
              'no_word_or_tex_in_outer_or_inner_archives': True,
              'old_main_sha256': OLD_MAIN, 'stage': str(STAGE)}
    dump('PACKED_RECEIPT.json', record)
    print(json.dumps(record, ensure_ascii=False, indent=2))

def publish():
    record = json.loads((ROOT / 'evidence' / 'PACKED_RECEIPT.json').read_text('utf-8'))
    review = json.loads((ROOT / 'evidence' / 'INDEPENDENT_NESTED_REVIEW.json').read_text('utf-8'))
    assert review['passed'] and review['fresh_parameter_inference_passed']
    assert review['main_archive_sha256'] == record['main_sha256']
    assert review['no_word_or_tex_recursive']
    assert digest(ROOT / MAIN) == record['main_sha256'] and stage_map() == record['outer_file_manifest']
    assert digest(BASE / MAIN) == OLD_MAIN
    with zipfile.ZipFile(BASE / MAIN) as old:
        old_map = {n.removeprefix(TEAM + '/'): sha(old.read(n)) for n in old.namelist() if not n.endswith('/')}
    current_map = {p.relative_to(BASE / TEAM).as_posix(): digest(p) for p in (BASE / TEAM).rglob('*') if p.is_file()}
    assert current_map == old_map, 'Live expanded materials changed after last verified publication.'
    for name in (PARAMS, CODEZIP):
        assert digest(BASE / name) == EXPECTED_INNER[name]
    assert_original_results()
    live = (BASE / TEAM).resolve()
    backup = (ROOT / 'backup').resolve()
    assert live.is_relative_to(BASE.resolve()) and backup.is_relative_to(ROOT.resolve())
    assert (backup / '旧展开作品目录').resolve().is_relative_to(ROOT.resolve())
    assert all((backup / name).resolve().is_relative_to(ROOT.resolve()) for name in (MAIN, PARAMS, CODEZIP))
    backup.mkdir()
    temporary = BASE / (TEAM + '-发布准备')
    assert not temporary.exists()
    shutil.copytree(STAGE, temporary)
    temp_map = {p.relative_to(temporary).as_posix(): digest(p) for p in temporary.rglob('*') if p.is_file()}
    assert temp_map == record['outer_file_manifest']
    # Preserve the old expanded package, old main ZIP, and former sibling ZIPs outside delivery folder.
    shutil.copy2(BASE / MAIN, backup / MAIN)
    for name in (PARAMS, CODEZIP):
        shutil.move(str(BASE / name), str(backup / name))
    shutil.move(str(live), str(backup / '旧展开作品目录'))
    temporary.rename(live)
    publish_tmp = BASE / (MAIN + '.publishing')
    assert not publish_tmp.exists()
    shutil.copy2(ROOT / MAIN, publish_tmp)
    assert digest(publish_tmp) == record['main_sha256']
    os.replace(publish_tmp, BASE / MAIN)
    assert digest(BASE / MAIN) == record['main_sha256']
    published_map = {p.relative_to(live).as_posix(): digest(p) for p in live.rglob('*') if p.is_file()}
    assert published_map == record['outer_file_manifest']
    assert not any(p.suffix.lower() in {'.doc', '.docx', '.tex'} for p in live.rglob('*'))
    record.update(published_main_path=str(BASE / MAIN), published_folder=str(live),
                  previous_materials_preserved=str(backup), independent_review_passed=True)
    dump('PUBLISHED_RECEIPT.json', record)
    print(json.dumps(record, ensure_ascii=False, indent=2))

if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('action', choices=['pack', 'publish'])
    args = parser.parse_args()
    pack() if args.action == 'pack' else publish()

"""Stage the already portable R12 dependencies plus all R13 research evidence."""
from pathlib import Path
import argparse, hashlib, json, shutil, zipfile

ROOT = Path(__file__).resolve().parent
WORK = ROOT.parent
DEST = WORK / 'deliverables/round13_structured_search_checkpoint'


def current_files():
    return [p for p in ROOT.rglob('*') if p.is_file()
            and '__pycache__' not in p.parts and p.suffix != '.log'
            and p.name not in ('reloaded_predictions.csv', 'MANIFEST.json')]


def refresh():
    current = DEST / 'round13'
    if current.exists():
        shutil.rmtree(current)
    for source in current_files():
        target = DEST / source.relative_to(WORK)
        target.parent.mkdir(parents=True, exist_ok=True)
        shutil.copy2(source, target)
    (DEST / 'START_HERE.txt').write_text(
        '第13轮实验检查点\n\n'
        '本轮说明：round13/README.md\n'
        '本轮汇总：round13/results/round_summary.json\n'
        '548条预测：round13/results/round13_research_predictions.csv\n'
        '三折三种子均值96.417445554，五折三种子均值96.430736360；尚未达到96.45。\n'
        '在此目录执行 python round13/train_export.py --rebuild-base 可从源码与数据重建。\n'
        'round8至round12是复现依赖及历史对照；当前交付入口是round13。\n',
        encoding='utf-8')


def stage():
    previous = WORK / 'deliverables/round12_structured_search_checkpoint'
    shutil.copytree(previous, DEST, dirs_exist_ok=True,
                    ignore=shutil.ignore_patterns('__pycache__', '*.log', 'MANIFEST.json'))
    refresh()
    print(json.dumps({'staged_directory': str(DEST), 'round13_files': len(current_files())}))


def pack():
    refresh()
    files = sorted(p for p in DEST.rglob('*') if p.is_file()
                   and '__pycache__' not in p.parts and p.suffix != '.log'
                   and p.name != 'MANIFEST.json')
    manifest = {str(p.relative_to(DEST)): {
        'bytes': p.stat().st_size, 'sha256': hashlib.sha256(p.read_bytes()).hexdigest()
    } for p in files}
    (DEST / 'MANIFEST.json').write_text(json.dumps(manifest, indent=2, ensure_ascii=False))
    archive = DEST.with_suffix('.zip')
    temporary = archive.with_suffix('.zip.tmp')
    with zipfile.ZipFile(temporary, 'w', zipfile.ZIP_DEFLATED, compresslevel=6) as z:
        for source in files + [DEST / 'MANIFEST.json']:
            z.write(source, str(Path(DEST.name) / source.relative_to(DEST)))
    temporary.replace(archive)
    print(json.dumps({'archive': str(archive), 'bytes': archive.stat().st_size,
                      'files': len(files) + 1,
                      'sha256': hashlib.sha256(archive.read_bytes()).hexdigest()}))


if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('--pack', action='store_true')
    args = parser.parse_args()
    pack() if args.pack else stage()

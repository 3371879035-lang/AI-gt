"""Publish only benchmark source and aggregate measurements, using the existing isolated Git transport."""
import importlib.util
import json
from pathlib import Path

ROOT = Path(__file__).resolve().parent
prior = ROOT.parent / '20261002_until22' / 'publication.py'
spec = importlib.util.spec_from_file_location('owned_gpu_publication', prior)
publication = importlib.util.module_from_spec(spec)
spec.loader.exec_module(publication)
transport = publication.transport
names = ('benchmark.py', 'GPU_BENCHMARK_SUMMARY.md', 'GPU_MEASUREMENTS.json', 'publish_gpu_probe.py')

def collect():
    return [dict(path=transport.PREFIX + 'gpu_probe_20261003/' + name,
                 mode='100644', type='blob', content=(ROOT / name).read_text('utf-8'))
            for name in names]

transport.collect = collect
original_api = transport.api

def api(endpoint, payload=None, **kwargs):
    if endpoint == 'git/commits' and payload is not None:
        payload = dict(payload, message='Verify isolated Intel Arc XPU training compute and CPU throughput controls')
    return original_api(endpoint, payload, **kwargs)

transport.api = api
if __name__ == '__main__':
    result = transport.publish(False)
    (ROOT / 'PUBLICATION_RECEIPT.json').write_text(json.dumps(result, ensure_ascii=False, indent=2) + '\n', 'utf-8')
    print(json.dumps(result, ensure_ascii=False))

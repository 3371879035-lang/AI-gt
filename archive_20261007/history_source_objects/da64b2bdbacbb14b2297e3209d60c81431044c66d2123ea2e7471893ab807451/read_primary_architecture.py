from pathlib import Path
import urllib.request,json,hashlib
O=Path(__file__).resolve().parent/'AUTHOR_REFERENCE';p=O/'PROVENANCE.json';v=json.loads(p.read_text());rel='examples/best_cifar10_9.65/cifar-10.prototxt';url=f"https://raw.githubusercontent.com/s9xie/DSN/{v['commit']}/{rel}";raw=urllib.request.urlopen(url,timeout=20).read();text=raw.decode();(O/'cifar10_reference.prototxt').write_bytes(raw);v['records'].append(dict(url=url,path=rel,sha256=hashlib.sha256(raw).hexdigest(),bytes=len(raw),executed=False));p.write_text(json.dumps(v,indent=2),encoding='utf-8');print(text)

import argparse,json,time
from pathlib import Path
p=argparse.ArgumentParser()
for k in ('request','request-sha256','admission','admission-sha256','outdir'):p.add_argument('--'+k,required=True)
a=p.parse_args();time.sleep(.3);o=Path(a.outdir);o.mkdir();(o/'RESULT.json').write_text(json.dumps({'simulation_only':True,'actual_scientific_updates':0,'actual_engineering_updates':0,'request':a.request,'request_sha256':a.request_sha256,'admission_sha256':a.admission_sha256}))

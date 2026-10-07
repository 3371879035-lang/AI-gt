import zipfile, hashlib, io, csv, json
import numpy as np
from pathlib import Path
D=Path(r"D:\AI+钢铁1"); KIT=Path(r"Z:\REPRO_KIT_POOL141")
ids=[str(x) for x in json.loads((KIT/"inputs"/"sample_ids.json").read_text(encoding="utf-8"))]
for tag in ("FINAL_A","FINAL_B","FINAL_C"):
    p=D/("求放过_%s_bf_tap_predict_round2.zip"%tag)
    z=zipfile.ZipFile(p); nm=z.namelist()
    raw=z.read("result.csv"); rd=list(csv.reader(io.StringIO(raw.decode("utf-8-sig"))))
    hdr=rd[0]; body=rd[1:]
    sid=[r[0] for r in body]; ir=np.array([float(r[1]) for r in body]); tv=np.array([float(r[2]) for r in body])
    ok_nm=(nm==["result.csv"]); ok_rows=(len(body)==322); ok_ids=(sid==ids); ok_fin=bool(np.isfinite(ir).all() and np.isfinite(tv).all())
    ok_pos=bool((ir>0).all() and (tv>0).all()); ok_hdr=(hdr==["sample_id","pred_tap_iron","pred_tap_time_len"])
    print("%-8s files=%s rows=%d ids_ok=%s hdr=%s finite=%s pos=%s | iron[%.1f..%.1f] time[%.1f..%.1f] | zip %s"%(
        tag,ok_nm,ok_rows,ok_ids,ok_hdr,ok_fin,ok_pos,ir.min(),ir.max(),tv.min(),tv.max(),
        hashlib.sha256(p.read_bytes()).hexdigest()[:16]))
# handover folder
H=Path(r"Z:\HANDOVER_SUBMIT"); H.mkdir(exist_ok=True); (H/"01_result_doc").mkdir(exist_ok=True); (H/"02_code_materials").mkdir(exist_ok=True)
for tag in ("FINAL_A","FINAL_B","FINAL_C"):
    src=D/("求放过_%s_bf_tap_predict_round2.zip"%tag); (H/"01_result_doc"/(src.name)).write_bytes(src.read_bytes())
print("handover folders:",[str(p) for p in H.iterdir()])
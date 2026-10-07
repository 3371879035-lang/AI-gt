"""Read-only CUDA gates; no optimizer/scientific updates and no query packet."""
import os, sys, json, time, hashlib, copy, platform, subprocess
from pathlib import Path
import torch
import psutil

ROOT = Path(__file__).resolve().parent
OUT = ROOT / "result"
OUT.mkdir(parents=True, exist_ok=True)
started = time.time()
pid = os.getpid()
cmdline = Path(f"/proc/{pid}/cmdline").read_bytes().replace(b"\0", b" ").decode("utf-8", "replace").strip()
process = psutil.Process(pid)
identity = {"schema": "operator_cuda_admission_driver_identity_v1", "pid": pid, "created_unix": process.create_time(),
            "exe": process.exe(), "cmdline": process.cmdline(), "hostname": platform.node(), "source_root": str(ROOT)}
(OUT / "DRIVER.json").write_text(json.dumps(identity, indent=2, sort_keys=True), encoding="utf-8")

def sha(p):
    h=hashlib.sha256()
    with open(p,"rb") as f:
        for b in iter(lambda:f.read(1<<20), b""): h.update(b)
    return h.hexdigest()

def dig_state(sd):
    h=hashlib.sha256()
    for k in sorted(sd):
        v=sd[k]
        if torch.is_tensor(v):
            h.update(k.encode()); h.update(v.detach().cpu().contiguous().numpy().tobytes())
        else:
            h.update(k.encode()); h.update(repr(v).encode())
    return h.hexdigest()

sys.path.insert(0, str(ROOT/"source"))
from mixed_operator import MixedOperatorSupernet, create_hard_model, extract_genotype
fit_path = ROOT/"FIT.pt"
fit = torch.load(fit_path, map_location="cpu", weights_only=False)
ids=list(map(str, fit["ids"])); raw=fit["raw22"]; y=fit["targets"]; n=len(ids)
split=json.loads((ROOT/"SPLIT.json").read_text(encoding="utf-8"))
A=split["A_indices"]; B=split["B_indices"]
assert len(A)==len(B)==n//2 and not set(A)&set(B) and sorted(A+B)==list(range(n))
fitA={"raw22":raw[A], "targets":y[A]}
dev=torch.device("cuda")
torch.manual_seed(742); torch.cuda.manual_seed_all(742)
m=MixedOperatorSupernet(fitA).to(dev)
x=raw[B].to(dev, dtype=torch.float32)
out=m(x)
assert list(out.shape)==[len(B),2] and bool(torch.isfinite(out).all())
out.mean().backward()
assert m.alpha.grad is not None and bool(torch.isfinite(m.alpha.grad).all())
assert m.op_coeff.grad is not None and bool(torch.isfinite(m.op_coeff.grad).all())
g=extract_genotype(m)
assert [sum(e["target"]==t for e in g["edges"]) for t in (0,1)] == [1,3]
h=create_hard_model(fit,g).to(dev)
hout=h(x)
assert list(hout.shape)==[len(B),2] and bool(torch.isfinite(hout).all())
hout.mean().backward()
for p in h.parameters():
    assert p.grad is not None and bool(torch.isfinite(p.grad).all())
opt=torch.optim.Adam(list(m.parameters()), lr=0.001)
snap={"model": copy.deepcopy(m.state_dict()), "optimizer": copy.deepcopy(opt.state_dict()),
      "rng": torch.get_rng_state().clone(), "cuda_rng": [s.clone() for s in torch.cuda.get_rng_state_all()]}
m2=MixedOperatorSupernet(fitA).to(dev); opt2=torch.optim.Adam(list(m2.parameters()), lr=0.001)
m2.load_state_dict(snap["model"]); opt2.load_state_dict(snap["optimizer"])
torch.set_rng_state(snap["rng"]); torch.cuda.set_rng_state_all(snap["cuda_rng"])
assert dig_state(m.state_dict()) == dig_state(m2.state_dict())
assert bool(torch.equal(torch.get_rng_state(), snap["rng"]))
assert all(torch.equal(a,b) for a,b in zip(torch.cuda.get_rng_state_all(), snap["cuda_rng"]))
report={
    "schema":"operator_cuda_admission_gate_readonly_v1", "pass":True, "driver_identity_sha256":sha(OUT/"DRIVER.json"),
    "hostname":platform.node(), "gpu":subprocess.check_output(["nvidia-smi","--query-gpu=name,driver_version","--format=csv,noheader"], text=True).strip(),
    "torch_version":torch.__version__, "cuda_runtime":torch.version.cuda,
    "packet":{"path":"FIT.pt","sha256":sha(fit_path),"schema":fit.get("schema"),"scope":fit.get("scope"),"rows":n,"raw_shape":list(raw.shape),"targets_shape":list(y.shape),"ids_unique":len(ids)==len(set(ids)),"finite":bool(torch.isfinite(raw).all() and torch.isfinite(y).all()),"positive_targets":bool((y>0).all()),"spout_values":sorted(set(int(v) for v in fit["category"].tolist()))},
    "AB_split":{"seed":742,"A_rows":len(A),"B_rows":len(B),"disjoint":True,"exhaustive":True,"A_ids_sha256":split["A_ids_sha256"],"B_ids_sha256":split["B_ids_sha256"],"split_sha256":sha(ROOT/"SPLIT.json")},
    "soft":{"shape":list(out.shape),"finite":True,"alpha_backward_finite":True,"op_coeff_backward_finite":True},
    "genotype":{"edges":[{"target":e["target"],"pair_id":e["pair_id"],"operator":e["operator"]} for e in g["edges"]],"quota":[1,3]},
    "hard":{"shape":list(hout.shape),"finite":True,"backward_finite":True,"no_alpha_parameter":not any(n=="alpha" for n,_ in h.named_parameters())},
    "state_restore":{"model_optimizer_rng_cuda_rng_exact":True,"optimizer_step":False},
    "training_started":False,"scientific_updates":0,"query_truth_read":False,"query_packet_present":False,"official_data_read":False,
    "source_sha256":sha(ROOT/"source"/"mixed_operator.py"),"source_path":"source/mixed_operator.py","elapsed_seconds":time.time()-started,
}
(OUT/"COMPLETED.json").write_text(json.dumps(report, indent=2, sort_keys=True), encoding="utf-8")
print(json.dumps(report, indent=2, sort_keys=True))

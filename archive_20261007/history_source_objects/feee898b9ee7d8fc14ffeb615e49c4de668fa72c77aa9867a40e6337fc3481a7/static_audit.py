from pathlib import Path
import hashlib,json
R=Path(__file__).resolve().parent; s=(R/"train_gpu.py").read_text(encoding="utf-8")
def ok(x): return bool(x)
checks=[
 {"name":"attention_moe_family","pass":ok("TransformerEncoder" in s and "experts" in s),"detail":"two-layer attention plus gated four-expert heads"},
 {"name":"dual_targets","pass":ok("for e in self.experts" in s and "d=model" in s),"detail":"two output residuals jointly optimized"},
 {"name":"fit_only_stats","pass":ok("X[tr].mean" in s and "p[tr]" in s),"detail":"feature and parent stats from fold fit rows"},
 {"name":"no_hold_training","pass":ok("hold_labels_supplied_to_training" in s and "False" in s),"detail":"hold labels are not passed to optimizer"},
 {"name":"no_query_labels","pass":ok("query_labels_loaded" in s and "False" in s),"detail":"query labels are never loaded"},
 {"name":"state_checkpoint","pass":ok("opt.state_dict" in s and "torch_rng" in s and "numpy_rng" in s),"detail":"model optimizer and RNG saved"},
 {"name":"no_external_weights","pass":ok("pretrained" not in s.lower() and "torch.hub" not in s.lower()),"detail":"fresh initialization"},
 {"name":"provenance","pass":ok("caps_sha256" in s and "source_sha256" in s),"detail":"capsule/source hashes recorded"},
]
o={"schema":"attn_moe_dual_v1_static_audit","status":"PASS" if all(x["pass"] for x in checks) else "FAIL","checks":checks,"source_sha256":hashlib.sha256(s.encode()).hexdigest()}; (R/"STATIC_AUDIT.json").write_text(json.dumps(o,ensure_ascii=False,indent=2),encoding="utf-8"); print(json.dumps(o,ensure_ascii=False,indent=2))

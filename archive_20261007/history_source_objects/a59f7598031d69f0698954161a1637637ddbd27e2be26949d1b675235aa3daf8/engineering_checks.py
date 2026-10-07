"""Engineering-only checks for the mixed-operator prototype.

Uses synthetic tensors solely to check shape, finite values, alpha/W
separation, genotype quota and fresh hard-model construction.  It never reads
the official FIT/query packets and never starts training.
"""
import hashlib
import json
from pathlib import Path

import torch

from mixed_operator import OPS, QUOTA, MixedOperatorSupernet, create_hard_model, extract_genotype, signed_log1p


def digest(obj):
    return hashlib.sha256(json.dumps(obj, sort_keys=True, separators=(",", ":")).encode()).hexdigest()


def main():
    torch.manual_seed(101)
    raw = torch.randn(24, 22)
    raw[:, 21] = torch.randint(0, 2, (24,), dtype=torch.float32)
    targets = torch.rand(24, 2) + 1.0
    fit = {"raw22": raw, "targets": targets}
    model = MixedOperatorSupernet(fit)
    assert len(model.weight_parameters()) == 6 and model.architecture_parameters() == [model.alpha]
    assert not ({id(p) for p in model.weight_parameters()} & {id(model.alpha)})
    model.op_coeff.data.normal_(0.0, 0.05)
    model.alpha.data.normal_(0.0, 0.2)
    model.zero_grad(set_to_none=True)
    pair_pi = model.alpha.logsumexp(-1).softmax(-1)
    op_pi = model.alpha.softmax(-1)
    assert torch.allclose((pair_pi[:, :, None] * op_pi).sum((-1, -2)), torch.ones(2))
    x0 = torch.zeros(1, requires_grad=True)
    signed_log1p(x0).sum().backward()
    assert abs(float(x0.grad) - 1.0) < 1e-6
    out = model(raw)
    assert out.shape == (24, 2) and bool(torch.isfinite(out).all())
    comp = model.components(raw)
    mask = comp["pair_mask_st"]
    assert torch.all((mask == 0) | (mask == 1))
    assert tuple(int(mask[t].sum()) for t in range(2)) == QUOTA
    opmask = comp["op_mask_st"]
    assert torch.all((opmask == 0) | (opmask == 1))
    assert torch.all(opmask.sum(-1) == 1)
    (out.mean()).backward()
    assert model.alpha.grad is not None and model.op_coeff.grad is not None
    genotype = extract_genotype(model)
    assert genotype["operators"] == list(OPS)
    assert tuple(sum(e["target"] == t for e in genotype["edges"]) for t in (0, 1)) == QUOTA
    assert len({(e["target"], e["pair_id"]) for e in genotype["edges"]}) == 4
    for target, quota in enumerate(QUOTA):
        expected = set(torch.topk(model.alpha.logsumexp(-1)[target], k=quota,
                                   largest=True, sorted=True).indices.tolist())
        actual = {e["pair_id"] for e in genotype["edges"] if e["target"] == target}
        assert expected == actual
        for edge in (e for e in genotype["edges"] if e["target"] == target):
            pair_id = edge["pair_id"]
            op_id = OPS.index(edge["operator"])
            assert int(comp["op_mask_st"][target, pair_id, op_id]) == 1
    hard = create_hard_model(fit, genotype)
    hout = hard(raw)
    assert hout.shape == (24, 2) and bool(torch.isfinite(hout).all())
    assert "alpha" not in dict(hard.named_parameters())
    hard.zero_grad(set_to_none=True)
    hout.mean().backward()
    assert hard.edge_coeff.grad is not None and bool(torch.isfinite(hard.edge_coeff.grad).all())
    # Make a visibly different operator genotype and ensure the graph digest
    # changes without running either model or consuming any official data.
    altered = json.loads(json.dumps(genotype))
    altered["edges"][0]["operator"] = OPS[(OPS.index(altered["edges"][0]["operator"]) + 1) % len(OPS)]
    assert digest(genotype) != digest(altered)
    print(json.dumps({"pass": True, "schema": "mixed_operator_engineering_checks_v1",
                      "operators": list(OPS), "quota": list(QUOTA),
                      "genotype_sha256": digest(genotype), "altered_genotype_sha256": digest(altered),
                      "training_started": False, "official_data_read": False}, indent=2))


if __name__ == "__main__":
    main()

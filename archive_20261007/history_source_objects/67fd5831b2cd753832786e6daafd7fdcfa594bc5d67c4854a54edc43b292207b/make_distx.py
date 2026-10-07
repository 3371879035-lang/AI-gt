from pathlib import Path
src = Path(r"D:\AI+钢铁\参赛团队编号-求放过-复赛-队长姓名\参赛团队编号-代码与数据\code\distribution.py").read_text(encoding="utf-8")
def rep(old, new):
    global src
    assert old in src, "anchor missing: " + old[:60]
    src = src.replace(old, new, 1)
# 1) extra defaults
rep('"batch_size": 128, "aux_weight": .2, "quantiles": [.1, .5, .9],',
    '"batch_size": 128, "aux_weight": .2, "quantiles": [.1, .5, .9], "mixup_alpha": 0.0, "input_noise": 0.0, "ema_decay": 0.0,')
# 2) arbitrary increasing quantiles
rep('    if not isinstance(p["quantiles"], (list, tuple)) or list(p["quantiles"]) != [.1, .5, .9]:\n        raise ValueError("This mechanism comparison fixes quantiles to [0.1, 0.5, 0.9]")\n    p["quantiles"] = [.1, .5, .9]',
    '    if not isinstance(p["quantiles"], (list, tuple)) or len(p["quantiles"]) != 3 or not (0 < p["quantiles"][0] < p["quantiles"][1] < p["quantiles"][2] < 1):\n        raise ValueError("quantiles must be three increasing values in (0,1)")\n    p["quantiles"] = [float(q) for q in p["quantiles"]]')
# 3) qlevels from the recipe
rep('    qlevels = torch.tensor([.1, .9], dtype=torch.float32)',
    '    qlevels = torch.tensor([p["quantiles"][0], p["quantiles"][2]], dtype=torch.float32)')
# 4) metadata
rep('quantile_levels=[.1, .5, .9],', 'quantile_levels=[float(q) for q in p["quantiles"]],')
# 5) EMA init
rep('    first = measure(0)', '    ema_state = None\n    first = measure(0)')
# 6) batch loop: mixup + input noise
rep('''        for start in range(0, len(x), p["batch_size"]):
            ids = order[start:start + p["batch_size"]]
            loss = loss_for(model(tx[ids]), ty[ids])''',
    '''        for start in range(0, len(x), p["batch_size"]):
            ids = order[start:start + p["batch_size"]]
            bx = tx[ids]; by = ty[ids]
            alpha = float(p.get("mixup_alpha", 0.0))
            if alpha > 0 and len(ids) > 1:
                lam = float(rng.beta(alpha, alpha))
                perm = rng.permutation(len(ids))
                bx = lam * bx + (1.0 - lam) * tx[ids[perm]]
                by = lam * by + (1.0 - lam) * ty[ids[perm]]
            noise = float(p.get("input_noise", 0.0))
            if noise > 0:
                bx = bx + torch.tensor(rng.normal(0.0, noise, size=tuple(bx.shape)), dtype=torch.float32)
            loss = loss_for(model(bx), by)''')
# 7) EMA update after optimizer.step()
rep('''            torch.nn.utils.clip_grad_norm_(model.parameters(), 5.)
            optimizer.step()''',
    '''            torch.nn.utils.clip_grad_norm_(model.parameters(), 5.)
            optimizer.step()
            decay = float(p.get("ema_decay", 0.0))
            if decay > 0:
                with torch.no_grad():
                    if ema_state is None:
                        ema_state = {k: v.detach().clone() for k, v in model.state_dict().items()}
                    else:
                        for k, v in model.state_dict().items():
                            if v.dtype.is_floating_point:
                                ema_state[k].mul_(decay).add_(v.detach(), alpha=1.0 - decay)
                            else:
                                ema_state[k] = v.detach().clone()''')
# 8) apply EMA before hashing/returning
rep('    state_hash = hashlib.sha256()', '    if ema_state is not None:\n        model.load_state_dict(ema_state)\n    state_hash = hashlib.sha256()')
Path(r"Z:\driver\distribution_x.py").write_text(src, encoding="utf-8")
import ast; ast.parse(src); print("distribution_x.py written, syntax ok")
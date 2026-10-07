"""Nested-stop neural research learners. Evaluation labels are not an input.

Every run selects epochs on an inner split of its training rows, then starts a
fresh model and refits on all training rows for that many epochs. Teacher OOF
predictions are constructed independently in each stage, including the inner
stage, so inner stopping labels cannot leak through a full-outer teacher.
"""
from __future__ import annotations

import hashlib
import importlib.util
from pathlib import Path
import time
import warnings

import numpy as np
from sklearn.model_selection import KFold, train_test_split
from threadpoolctl import threadpool_limits


FAMILIES = ("direct_attention", "residual_attention", "additive_neural")
DEFAULTS = {
    "family": "direct_attention", "width": 32, "depth": 2,
    "max_epochs": 160, "patience": 20, "min_epochs": 20,
    "dropout": .15, "weight_decay": .01, "lr": .001,
    "target_scope": "both", "target": "raw", "teacher_kind": "none",
    "residual_penalty": 0., "batch_size": 256, "inner_fraction": .2,
    "early_stop_min_delta": 1e-6, "pair_count": 0, "pair_names": None,
    "teacher_oof_folds": 3, "pair_mode": "product",
    "input_features": None, "residual_scale": "target",
    "additive_attention": False, "attention_scale": .1,
    "attention_width": 32, "attention_depth": 1, "teacher_eval_mode": "full",
    "main_warmup_epochs": 0, "freeze_main_after_warmup": False,
    "attention_graph": "full",
    "attention_pooling": "post_norm",
    "optimizer_transition": "reset", "main_post_warmup_lr_factor": 1.0,
}
SUPPORTED_FIELDS = tuple(DEFAULTS)


def _digest(a):
    return hashlib.sha256(np.asarray(a, dtype="<i8").tobytes()).hexdigest()


def validate_recipe(recipe):
    unknown = set(recipe) - set(DEFAULTS)
    if unknown:
        raise ValueError("Unsupported recipe fields: " + ", ".join(sorted(unknown)))
    p = dict(DEFAULTS, **recipe)
    for name in ("width", "depth", "max_epochs", "patience", "min_epochs",
                 "batch_size", "pair_count", "teacher_oof_folds", "attention_width", "attention_depth", "main_warmup_epochs"):
        if isinstance(p[name], bool) or int(p[name]) != p[name]:
            raise ValueError(f"{name} must be an integer")
        p[name] = int(p[name])
    for name in ("dropout", "weight_decay", "lr", "residual_penalty",
                 "inner_fraction", "early_stop_min_delta", "attention_scale", "main_post_warmup_lr_factor"):
        p[name] = float(p[name])
        if not np.isfinite(p[name]):
            raise ValueError(f"{name} must be finite")
    if p["family"] not in FAMILIES or p["target"] not in ("raw", "log"):
        raise ValueError("Unknown neural family or target")
    if not isinstance(p["additive_attention"], bool):
        raise ValueError("additive_attention must be boolean")
    if p["additive_attention"] and p["family"] != "additive_neural":
        raise ValueError("additive_attention requires additive_neural")
    if p["attention_graph"] not in ("full", "declared_pairs"):
        raise ValueError("attention_graph must be full or declared_pairs")
    if p["attention_pooling"] not in ("post_norm", "token_norm"):
        raise ValueError("attention_pooling must be post_norm or token_norm")
    if p["attention_pooling"] != "post_norm" and p["family"] == "additive_neural" and not p["additive_attention"]:
        raise ValueError("attention_pooling requires an attention branch")
    if p["attention_graph"] != "full":
        if p["family"] == "additive_neural" and not p["additive_attention"]:
            raise ValueError("attention_graph requires an attention branch")
        if not p["pair_names"]:
            raise ValueError("declared_pairs requires nonempty explicit pair_names")
        if p["attention_pooling"] != "token_norm":
            raise ValueError("declared_pairs requires token_norm pooling to preserve disconnected-component isolation")
    if not (0 < p["attention_scale"] <= 1 and 4 <= p["attention_width"] <= 128
            and p["attention_width"] % 4 == 0 and 1 <= p["attention_depth"] <= 4):
        raise ValueError("Invalid attention branch scale, width or depth")
    if not p["additive_attention"] and any(p[k] != DEFAULTS[k] for k in
            ("attention_scale", "attention_width", "attention_depth")):
        raise ValueError("Customized attention branch settings require additive_attention")
    if not isinstance(p["freeze_main_after_warmup"], bool):
        raise ValueError("freeze_main_after_warmup must be boolean")
    if not 0 <= p["main_warmup_epochs"] <= 400:
        raise ValueError("main_warmup_epochs must be in [0,400]")
    if p["main_warmup_epochs"] and not p["additive_attention"]:
        raise ValueError("main_warmup_epochs requires additive_attention")
    if p["freeze_main_after_warmup"] and not (p["additive_attention"] and p["main_warmup_epochs"]):
        raise ValueError("freeze_main_after_warmup requires additive_attention and positive main_warmup_epochs")
    if p["optimizer_transition"] not in ("reset", "carry_main"):
        raise ValueError("optimizer_transition must be reset or carry_main")
    if not 0 < p["main_post_warmup_lr_factor"] <= 1:
        raise ValueError("main_post_warmup_lr_factor must be in (0, 1]")
    if p["optimizer_transition"] == "carry_main" and not (
            p["additive_attention"] and p["main_warmup_epochs"] and not p["freeze_main_after_warmup"]):
        raise ValueError("carry_main requires positive main warmup and joint additive Attention")
    if p["main_post_warmup_lr_factor"] != 1 and p["optimizer_transition"] != "carry_main":
        raise ValueError("Two-timescale updates require carry_main")
    if p["teacher_eval_mode"] not in ("full", "crossfit_mean"):
        raise ValueError("teacher_eval_mode must be full or crossfit_mean")
    if p["teacher_eval_mode"] != "full" and p["teacher_kind"] != "v16":
        raise ValueError("teacher_eval_mode=crossfit_mean requires teacher_kind=v16")
    if p["target_scope"] not in ("iron", "time", "both") or p["teacher_kind"] not in ("none", "v16"):
        raise ValueError("Unknown target_scope or teacher_kind")
    if p["family"] == "residual_attention" and p["teacher_kind"] != "v16":
        raise ValueError("residual_attention requires teacher_kind=v16")
    if p["family"] == "direct_attention" and p["teacher_kind"] != "none":
        raise ValueError("Use residual_attention for teacher-based attention")
    if p["residual_scale"] not in ("target", "oof_residual"):
        raise ValueError("residual_scale must be target or oof_residual")
    if p["residual_scale"] == "oof_residual" and p["teacher_kind"] != "v16":
        raise ValueError("residual_scale=oof_residual requires teacher_kind=v16")
    if p["input_features"] is not None:
        subset = p["input_features"]
        if (not isinstance(subset, (list, tuple)) or not subset or
            any(not isinstance(n, str) or not n for n in subset) or len(set(subset)) != len(subset)):
            raise ValueError("input_features must be a nonempty list of unique feature names")
        p["input_features"] = list(subset)
    if not (4 <= p["width"] <= 128 and p["width"] % 4 == 0 and 1 <= p["depth"] <= 4):
        raise ValueError("width must be a multiple of 4 in [4,128]; depth counts 1..4 actual layers")
    if not (1 <= p["max_epochs"] <= 800 and 1 <= p["patience"] <= 100 and 0 <= p["min_epochs"] <= p["max_epochs"]):
        raise ValueError("Invalid epoch or patience bounds")
    if not (0 <= p["dropout"] < .7 and 0 <= p["weight_decay"] <= 1 and 0 < p["lr"] <= .03):
        raise ValueError("Invalid optimizer or dropout parameters")
    if not (0 <= p["residual_penalty"] <= 10 and 0 <= p["early_stop_min_delta"] <= .01):
        raise ValueError("Invalid residual penalty or stopping delta")
    if p["residual_penalty"] and p["teacher_kind"] == "none":
        raise ValueError("residual_penalty requires a teacher")
    if not (16 <= p["batch_size"] <= 2048 and .1 <= p["inner_fraction"] <= .4):
        raise ValueError("Invalid batch size or inner fraction")
    if not (0 <= p["pair_count"] <= 16 and 2 <= p["teacher_oof_folds"] <= 5):
        raise ValueError("Invalid additive pair count or OOF folds")
    if p["pair_count"] and p["family"] != "additive_neural":
        raise ValueError("pair_count applies only to additive_neural")
    if p["pair_mode"] not in ("product", "bivariate", "product_augmented"):
        raise ValueError("Unknown pair_mode")
    if p["pair_mode"] in ("bivariate", "product_augmented") and (p["family"] != "additive_neural" or not p["pair_names"]):
        raise ValueError("pair_mode=bivariate requires additive_neural with explicit pair_names")
    if p["pair_names"] is not None:
        if p["pair_count"]:
            raise ValueError("pair_names requires pair_count=0")
        pairs = p["pair_names"]
        if not isinstance(pairs, (list, tuple)) or len(pairs) > 16 or any(
            not isinstance(v, (list, tuple)) or len(v) != 2 or
            any(not isinstance(n, str) for n in v) or v[0] == v[1] for v in pairs
        ):
            raise ValueError("pair_names must contain at most 16 distinct-feature string pairs")
        if len({tuple(sorted(v)) for v in pairs}) != len(pairs):
            raise ValueError("Duplicate pair_names")
        p["pair_names"] = [list(v) for v in pairs]
    return p


class Preprocess:
    def fit(self, x):
        with warnings.catch_warnings():
            warnings.simplefilter("ignore", RuntimeWarning)
            self.median = np.nanmedian(np.where(np.isfinite(x), x, np.nan), axis=0)
        self.median = np.nan_to_num(self.median)
        a = np.where(np.isfinite(x), x, self.median)
        self.mean = a.mean(axis=0)
        self.scale = np.maximum(a.std(axis=0), 1e-6)
        return self

    def transform(self, x):
        a = np.where(np.isfinite(x), x, self.median)
        return np.clip((a - self.mean) / self.scale, -12., 12.).astype(np.float32)


def _legacy():
    source = Path(__file__).resolve().parents[1] / "massdream_rrsi_v2_20260926" / "learners.py"
    spec = importlib.util.spec_from_file_location("_overnight_legacy_learners", source)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def _teacher_v16(x, y, xe, feature_names):
    return _legacy()._teacher_v16(x, y, xe, feature_names)


def _teachers(x, y, xe, p, seed, feature_names, original_indices):
    if p["teacher_kind"] == "none":
        return None, None, {"kind": "none", "fit_count": 0}
    oof = np.empty_like(y)
    coverage = np.zeros(len(x), dtype=int)
    trace = []
    evaluation_folds = []
    crossfit_mean = p["teacher_eval_mode"] == "crossfit_mean"
    for tr, va in KFold(p["teacher_oof_folds"], shuffle=True, random_state=seed).split(x):
        queries = np.vstack([x[va], xe]) if crossfit_mean else x[va]
        fold_predictions = _teacher_v16(x[tr], y[tr], queries, feature_names)
        oof[va] = fold_predictions[:len(va)]
        if crossfit_mean:
            evaluation_folds.append(fold_predictions[len(va):])
        coverage[va] += 1
        trace.append({"train_indices": original_indices[tr].tolist(),
                      "prediction_indices": original_indices[va].tolist(),
                      "overlap": 0})
    if not np.all(coverage == 1):
        raise RuntimeError("Invalid OOF coverage")
    evaluation = (np.mean(evaluation_folds, axis=0) if crossfit_mean else
        _teacher_v16(x, y, xe, feature_names))
    if not np.isfinite(oof).all() or not np.isfinite(evaluation).all() or np.any(oof <= 0) or np.any(evaluation <= 0):
        raise FloatingPointError("Invalid teacher predictions")
    fit_count = p["teacher_oof_folds"] + (0 if crossfit_mean else 1)
    return oof, evaluation, {"kind": "v16", "fit_count": fit_count,
        "component_fit_count": 2 * fit_count, "evaluation_mode": p["teacher_eval_mode"],
        "oof": True, "oof_trace": trace, "coverage_exactly_once": True,
        "evaluation_teacher_train_indices": None if crossfit_mean else original_indices.tolist(),
        "evaluation_teacher_fold_train_indices": [f["train_indices"] for f in trace] if crossfit_mean else None,
        "source_sha256": _legacy()._history_components()[2],
        "description": "Retrained V16 IMQ joint + pressure-Time components, not complete V20Y",
        "evaluation_aggregation": ("Mean of K fold-trained teachers; OOF train rows each see one teacher. Equal fit sizes do not imply matched prediction variance."
            if crossfit_mean else "One teacher refitted on all stage-training rows")}


def _attention_graph(feature_count, p):
    """Boolean forbidden-edge mask; no links through unpaired/teacher tokens.

    These are layer-local edges. Multiple layers can propagate information along
    paths in the declared graph; disconnected components remain isolated.
    """
    if p.get("attention_graph", "full") == "full":
        return None, {"attention_graph": "full", "attention_token_count": feature_count,
            "attention_allowed_directed_edges": feature_count * feature_count,
            "attention_allowed_off_diagonal_edges": feature_count * (feature_count - 1)}
    pairs = p["_pair_indices"]
    appended = p["family"] != "additive_neural"
    base_count = feature_count - len(pairs) if appended else feature_count
    original_count = len(p["_input_indices"]) if "_input_indices" in p else base_count - (2 if p["teacher_kind"] != "none" else 0)
    allowed = np.eye(feature_count, dtype=bool)
    product_links = []
    for offset, (i, j) in enumerate(pairs):
        if not (0 <= i < original_count and 0 <= j < original_count):
            raise ValueError("Declared attention endpoints must be original network features")
        allowed[i, j] = allowed[j, i] = True
        if appended:
            k = base_count + offset
            allowed[k, i] = allowed[i, k] = True
            allowed[k, j] = allowed[j, k] = True
            product_links.append({"token": k, "sources": [i, j]})
    return ~allowed, {"attention_graph": "declared_pairs", "attention_token_count": feature_count,
        "attention_allowed_directed_edges": int(allowed.sum()),
        "attention_allowed_off_diagonal_edges": int(allowed.sum()) - feature_count,
        "attention_product_links": product_links,
        "attention_graph_semantics": "Layer-local undirected declared edges plus self; depth permits multi-hop paths within connected components"}


def _build_net(feature_count, p):
    import torch
    from torch import nn

    class Attention(nn.Module):
        def __init__(self, width=None, depth=None):
            super().__init__()
            w = p["width"] if width is None else width
            self.feature_weight = nn.Parameter(torch.randn(feature_count, w) * .05)
            self.feature_bias = nn.Parameter(torch.randn(feature_count, w) * .05)
            block = nn.TransformerEncoderLayer(w, nhead=4, dim_feedforward=2*w,
                dropout=p["dropout"], activation="gelu", batch_first=True, norm_first=True)
            self.blocks = nn.TransformerEncoder(block, p["depth"] if depth is None else depth, enable_nested_tensor=False)
            self.norm = nn.LayerNorm(w)
            self.head = nn.Linear(w, 2)
            nn.init.zeros_(self.head.weight)
            nn.init.zeros_(self.head.bias)
            self.skip = nn.Linear(feature_count, 2, bias=False)
            nn.init.zeros_(self.skip.weight)
            forbidden, self.graph_metadata = _attention_graph(feature_count, p)
            self.register_buffer("attention_mask", None if forbidden is None else torch.tensor(forbidden, dtype=torch.bool))

        def encode_tokens(self, a):
            h = a[:, :, None] * self.feature_weight + self.feature_bias
            # Keep the unrestricted path exactly as before, including call shape.
            return self.blocks(h) if self.attention_mask is None else self.blocks(h, mask=self.attention_mask)

        def forward(self, a):
            h = self.encode_tokens(a)
            pooled = self.norm(h).mean(dim=1) if p.get("attention_pooling", "post_norm") == "token_norm" else self.norm(h.mean(dim=1))
            return self.head(pooled) + self.skip(a)

    class Additive(nn.Module):
        def __init__(self):
            super().__init__()
            self.pairs = p["_pair_indices"]
            self.channels = feature_count + len(self.pairs)
            w = p["width"]
            self.input_weight = nn.Parameter(torch.randn(self.channels, w) * .15)
            self.input_bias = nn.Parameter(torch.zeros(self.channels, w))
            self.pair_second_weight = (nn.Parameter(torch.randn(len(self.pairs), w) * .15)
                if p["pair_mode"] == "bivariate" else None)
            self.weights = nn.ParameterList([nn.Parameter(torch.randn(self.channels, w, w) / np.sqrt(w)) for _ in range(p["depth"]-1)])
            self.biases = nn.ParameterList([nn.Parameter(torch.zeros(self.channels, w)) for _ in range(p["depth"]-1)])
            self.head_weight = nn.Parameter(torch.zeros(self.channels, w, 2))
            self.bias = nn.Parameter(torch.zeros(2))
            self.drop = nn.Dropout(p["dropout"])
            self.coordinate_weight = (nn.Parameter(torch.zeros(len(self.pairs),2,w))
                if p["pair_mode"] == "product_augmented" else None)

        def forward(self, a):
            original = a
            if self.pairs:
                pair_values = ([a[:, i] for i, j in self.pairs] if self.pair_second_weight is not None
                    else [a[:, i] * a[:, j] for i, j in self.pairs])
                a = torch.cat([a] + [v[:, None] for v in pair_values], dim=1)
            h = a[:, :, None] * self.input_weight + self.input_bias
            if self.pair_second_weight is not None:
                second = torch.stack([original[:, j] for i, j in self.pairs], dim=1)
                h = torch.cat([h[:, :feature_count], h[:, feature_count:] + second[:, :, None] * self.pair_second_weight], dim=1)
            if self.coordinate_weight is not None:
                coordinates = torch.stack([original[:,[i,j]] for i,j in self.pairs],dim=1)
                extra = torch.einsum('bpi,piw->bpw',coordinates,self.coordinate_weight)
                h = torch.cat([h[:,:feature_count],h[:,feature_count:]+extra],dim=1)
            h = self.drop(torch.nn.functional.gelu(h))
            for w, b in zip(self.weights, self.biases):
                h = self.drop(torch.nn.functional.gelu(torch.einsum("bfh,fhk->bfk", h, w) + b))
            return torch.einsum("bfh,fho->bo", h, self.head_weight) / np.sqrt(self.channels) + self.bias

    class AdditiveAttention(nn.Module):
        def __init__(self):
            super().__init__()
            self.main = Additive()
            self.attention = Attention(p["attention_width"], p["attention_depth"])
            # A fixed nonzero scale permits head gradients at zero initialization.
            self.attention_scale = p["attention_scale"]

        def forward(self, a):
            return self.main(a) + self.attention_scale * self.attention(a)

    return (AdditiveAttention() if p["additive_attention"] else Additive()) if p["family"] == "additive_neural" else Attention()


def _attention_pair_tokens(a, ae, pairs):
    """Append train-standardized products without moving original/teacher columns."""
    if not pairs:
        return a, ae, {"count": 0}
    products = np.column_stack([a[:, i] * a[:, j] for i, j in pairs])
    eval_products = np.column_stack([ae[:, i] * ae[:, j] for i, j in pairs])
    mean, scale = products.mean(axis=0), np.maximum(products.std(axis=0), 1e-6)
    tokens = np.clip((products - mean) / scale, -12., 12.)
    eval_tokens = np.clip((eval_products - mean) / scale, -12., 12.)
    return (np.column_stack([a, tokens]).astype(np.float32),
        np.column_stack([ae, eval_tokens]).astype(np.float32),
        {"count": len(pairs), "mean": mean.tolist(), "scale": scale.tolist(),
         "token_start_column": a.shape[1], "fit_rows": len(a)})


def _stage(x, y, xe, p, seed, feature_names, original_indices, *, stop_y=None, fixed_epochs=None):
    import torch
    torch.manual_seed(seed)
    network_indices = p["_input_indices"]
    pre = Preprocess().fit(x[:, network_indices])
    a, ae = pre.transform(x[:, network_indices]), pre.transform(xe[:, network_indices])
    coordinates = np.log(y) if p["target"] == "log" else y
    center = coordinates.mean(axis=0)
    scale = np.maximum(coordinates.std(axis=0), 1e-6)
    loss_scale = np.maximum(y.mean(axis=0), 1e-6)
    teacher_train, teacher_eval, teacher_meta = _teachers(x, y, xe, p, seed, feature_names, original_indices)
    def encode(t):
        return ((np.log(t) if p["target"] == "log" else t) - center) / scale
    bt = np.zeros_like(y) if teacher_train is None else encode(teacher_train)
    be = np.zeros((len(xe), 2)) if teacher_eval is None else encode(teacher_eval)
    correction_gain = (np.maximum((encode(y) - bt).std(axis=0), 1e-6)
        if p["residual_scale"] == "oof_residual" else np.ones(2))
    representation_meta = {"network_feature_names": p["_network_names"],
        "network_feature_indices": network_indices, "teacher_input_dimensions": x.shape[1] if teacher_train is not None else 0,
        "teacher_feature_names": list(feature_names) if teacher_train is not None and feature_names is not None else None,
        "residual_scale": p["residual_scale"], "correction_gain": correction_gain.tolist(),
        "correction_gain_fit_rows": len(y),
        "correction_gain_coordinate": "log_target_standardized" if p["target"] == "log" else "raw_target_standardized",
        "correction_gain_definition": "std(encoded_training_target - encoded_OOF_teacher), floor 1e-6" if p["residual_scale"] == "oof_residual" else "identity"}
    if teacher_train is not None:
        a, ae = np.column_stack([a, bt]).astype(np.float32), np.column_stack([ae, be]).astype(np.float32)
    pair_tokens = {"count": 0}
    if p["family"] != "additive_neural":
        a, ae, pair_tokens = _attention_pair_tokens(a, ae, p["_pair_indices"])
    model = _build_net(a.shape[1], p)
    architecture_meta = {"architecture": (
        "pretrained additive + scaled attention with frozen main" if p["freeze_main_after_warmup"] else
        "pretrained additive + jointly fine-tuned scaled attention" if p["main_warmup_epochs"] else
        "additive + scaled jointly-trained attention") if p["additive_attention"] else p["family"]}
    if p["additive_attention"]:
        architecture_meta.update(main_parameters=sum(v.numel() for v in model.main.parameters()),
            attention_parameters=sum(v.numel() for v in model.attention.parameters()),
            attention_scale=p["attention_scale"], attention_input_dimensions=a.shape[1])
    if p["additive_attention"] or p["family"] != "additive_neural":
        architecture_meta.update(_attention_graph(a.shape[1], p)[1], attention_pooling=p["attention_pooling"])
    tx, ty, tb = [torch.tensor(v, dtype=torch.float32) for v in (a, y, bt)]
    tc, ts, tls = [torch.tensor(v, dtype=torch.float32) for v in (center, scale, loss_scale)]
    scope = [0, 1] if p["target_scope"] == "both" else [0] if p["target_scope"] == "iron" else [1]
    mask = torch.zeros(2)
    mask[scope] = 1.
    gain = torch.tensor(correction_gain, dtype=torch.float32)
    def decode(z):
        raw = z * ts + tc
        return torch.exp(raw.clamp(-20, 20)) if p["target"] == "log" else raw
    def predict(features, base, main_only=False):
        model.eval()
        outputs = []
        with torch.no_grad():
            for k in range(0, len(features), p["batch_size"]):
                f = torch.tensor(features[k:k+p["batch_size"]], dtype=torch.float32)
                b = torch.tensor(base[k:k+p["batch_size"]], dtype=torch.float32)
                outputs.append(decode(b + (model.main(f) if main_only else model(f)) * mask * gain).numpy())
        return np.concatenate(outputs).astype(np.float64)
    rng = np.random.default_rng(seed)
    def train_epoch(active_model, optimizer):
        model.train()
        if active_model is model and p["freeze_main_after_warmup"]:
            model.main.eval()  # Frozen function also has deterministic dropout behavior.
        order = rng.permutation(len(x))
        total = 0.
        for k in range(0, len(x), p["batch_size"]):
            ix = order[k:k+p["batch_size"]]
            correction = active_model(tx[ix]) * mask * gain
            prediction = decode(tb[ix] + correction)
            data_loss = torch.mean(torch.abs(prediction[:, scope] - ty[ix][:, scope]) / tls[scope])
            loss = data_loss
            if p["residual_penalty"]:
                delta = (prediction[:, scope] - decode(tb[ix])[:, scope]) / tls[scope]
                loss = loss + p["residual_penalty"] * torch.mean(delta.square())
            if not torch.isfinite(loss):
                raise FloatingPointError("Nonfinite neural loss")
            optimizer.zero_grad(set_to_none=True)
            loss.backward()
            torch.nn.utils.clip_grad_norm_([v for v in active_model.parameters() if v.requires_grad], 5.)
            optimizer.step()
            total += float(data_loss.detach()) * len(ix)
        return total / len(x)

    warmup_curve = []
    if p["main_warmup_epochs"]:
        warmup_optimizer = torch.optim.AdamW(model.main.parameters(), lr=p["lr"], weight_decay=p["weight_decay"])
        for warm_epoch in range(1, p["main_warmup_epochs"] + 1):
            warmup_curve.append({"epoch": warm_epoch,
                "fit_normalized_mae": train_epoch(model.main, warmup_optimizer)})
    # Snapshot main-only predictions before residual learning. No evaluation labels
    # select warmup length, including in the inner stopping stage.
    main_evaluation = predict(ae, be, main_only=True) if p["additive_attention"] else None
    main_training = predict(a, bt, main_only=True) if p["additive_attention"] else None
    if p["freeze_main_after_warmup"]:
        for parameter in model.main.parameters():
            parameter.requires_grad_(False)
            parameter.grad = None  # Do not retain warmup gradients in later clipping.
    # Control reproduces the old reset exactly. Carry mode preserves AdamW's
    # first/second moments and step count for the already-trained main branch;
    # only the newly active Attention parameters start with empty optimizer state.
    main_warmup_state = ({key: value.detach().clone() for key, value in model.main.state_dict().items()}
                         if p["additive_attention"] else {})
    if p["optimizer_transition"] == "carry_main":
        optimizer = warmup_optimizer
        optimizer.param_groups[0]["lr"] = p["lr"] * p["main_post_warmup_lr_factor"]
        optimizer.add_param_group({"params": list(model.attention.parameters()), "lr": p["lr"]})
    else:
        optimizer = torch.optim.AdamW([v for v in model.parameters() if v.requires_grad], lr=p["lr"], weight_decay=p["weight_decay"])
    def optimizer_steps(part):
        values = [int(optimizer.state.get(parameter, {}).get("step", 0)) for parameter in part.parameters()]
        return {"min": min(values), "max": max(values), "parameters_with_state": sum(v > 0 for v in values)}
    def adam_state_hash(opt, part):
        h = hashlib.sha256()
        for index, parameter in enumerate(part.parameters()):
            h.update(str(index).encode())
            state = opt.state.get(parameter, {})
            for key in sorted(state):
                value = state[key]
                h.update(key.encode())
                h.update(value.detach().cpu().numpy().tobytes() if torch.is_tensor(value) else repr(value).encode())
        return h.hexdigest()
    transition_meta = {"optimizer_transition": p["optimizer_transition"],
        "warmup_main_adam_state_sha256": adam_state_hash(warmup_optimizer, model.main) if p["main_warmup_epochs"] else None,
        "initial_joint_main_adam_state_sha256": adam_state_hash(optimizer, model.main) if p["additive_attention"] else None,
        "main_post_warmup_lr_factor": p["main_post_warmup_lr_factor"],
        "optimizer_main_steps_before_joint": optimizer_steps(model.main) if p["additive_attention"] else None,
        "optimizer_attention_steps_before_joint": optimizer_steps(model.attention) if p["additive_attention"] else None}
    def main_hash():
        if not p['additive_attention']:return None
        h=hashlib.sha256()
        for key,value in model.main.state_dict().items():
            h.update(key.encode());h.update(value.detach().cpu().numpy().tobytes())
        return h.hexdigest()
    warmup_meta = {"main_state_after_warmup": main_hash(), "warmup_epochs": p["main_warmup_epochs"],
        "warmup_optimization_steps": p["main_warmup_epochs"] * int(np.ceil(len(x) / p["batch_size"])),
        "warmup_curve": warmup_curve, "main_frozen_after_warmup": p["freeze_main_after_warmup"],
        "warmup_selection": "Fixed recipe length; stage-training labels only; declared optimizer transition for post-warmup phase",
        **transition_meta}
    curve, best_epoch, best_loss, stale = [], 0, float("inf"), 0
    if stop_y is not None:
        best_loss = float(np.mean(np.abs(predict(ae, be)[:, scope] - stop_y[:, scope]) / loss_scale[scope]))
        curve.append({"epoch": 0, "inner_stop_normalized_mae": best_loss})
    epochs = p["max_epochs"] if fixed_epochs is None else int(fixed_epochs)
    epoch = 0
    for epoch in range(1, epochs + 1):
        fit_loss = train_epoch(model, optimizer)
        if stop_y is not None:
            value = float(np.mean(np.abs(predict(ae, be)[:, scope] - stop_y[:, scope]) / loss_scale[scope]))
            curve.append({"epoch": epoch, "inner_fit_normalized_mae": fit_loss, "inner_stop_normalized_mae": value})
            if value < best_loss - p["early_stop_min_delta"]:
                best_loss, best_epoch, stale = value, epoch, 0
            else:
                stale += 1
            if epoch >= p["min_epochs"] and stale >= p["patience"]:
                break
    warmup_meta["main_state_after_training"] = main_hash()
    if p["additive_attention"]:
        # Diagnostics are measured after training; they never determine updates,
        # preprocessing, epoch selection, or any candidate's recipe.
        drift_squared = sum(float((value - main_warmup_state[key]).double().square().sum())
                            for key, value in model.main.state_dict().items())
        norm_squared = sum(float(value.double().square().sum()) for value in main_warmup_state.values())
        final_main_evaluation, final_main_training = predict(ae, be, True), predict(a, bt, True)
        final_evaluation, final_training = predict(ae, be), predict(a, bt)
        warmup_meta.update(main_parameter_drift_l2=float(np.sqrt(drift_squared)),
            main_parameter_relative_drift_l2=float(np.sqrt(drift_squared / max(norm_squared, 1e-30))),
            main_training_prediction_drift_mae=np.abs(final_main_training - main_training).mean(0).tolist(),
            main_eval_prediction_drift_mae=np.abs(final_main_evaluation - main_evaluation).mean(0).tolist(),
            attention_training_contribution_mae=np.abs(final_training - final_main_training).mean(0).tolist(),
            attention_eval_contribution_mae=np.abs(final_evaluation - final_main_evaluation).mean(0).tolist(),
            optimizer_main_steps_after_joint=optimizer_steps(model.main),
            optimizer_attention_steps_after_joint=optimizer_steps(model.attention))
    if stop_y is not None:
        return None, {"best_epochs": best_epoch, "epochs_executed": epoch,
            "best_inner_stop_normalized_mae": best_loss, "curve": curve,
            "teacher": teacher_meta, **warmup_meta, "preprocessing_mean": pre.mean.tolist(),
            "preprocessing_scale": pre.scale.tolist(), "target_mean": center.tolist(),
            "target_scale": scale.tolist(), "loss_scale": loss_scale.tolist(),
            "pair_tokens": pair_tokens, "network_input_dimensions": a.shape[1], **representation_meta, **architecture_meta}
    evaluation, training = predict(ae, be), predict(a, bt)
    meta = {"actual_epochs": epochs + p["main_warmup_epochs"], "post_warmup_epochs": epochs,
        "trainable_parameters": sum(v.numel() for v in model.parameters() if v.requires_grad),
        "total_parameters": sum(v.numel() for v in model.parameters()),
        "optimization_steps": (epochs + p["main_warmup_epochs"]) * int(np.ceil(len(x) / p["batch_size"])),
        "main_eval_predictions": main_evaluation, "main_train_predictions": main_training, **warmup_meta,
        "final_main_eval_predictions": final_main_evaluation if p["additive_attention"] else None,
        "final_main_train_predictions": final_main_training if p["additive_attention"] else None,
        "teacher": teacher_meta, "teacher_eval_predictions": teacher_eval,
        "train_predictions": training, "train_prediction_teacher": "OOF teacher + fitted residual" if teacher_train is not None else "fitted direct model",
        "preprocessing_mean": pre.mean.tolist(), "preprocessing_scale": pre.scale.tolist(),
        "target_mean": center.tolist(), "target_scale": scale.tolist(), "loss_scale": loss_scale.tolist(),
        "pair_tokens": pair_tokens, "network_input_dimensions": a.shape[1], **representation_meta, **architecture_meta}
    return evaluation, meta


def fit_predict(recipe, X_train, y_train, X_eval, seed=260927, feature_names=None):
    """Positive Nx2 predictions, metadata; ndarray diagnostics must be stripped for JSON.

The outer evaluation matrix is used only for final inference. It cannot affect
preprocessing, teacher fitting, gradient steps, or selected epochs. `depth` is
the actual number of Transformer/additive layers, not a zero-based index.
"""
    import torch
    started = time.perf_counter()
    p = validate_recipe(recipe)
    x, y, xe = [np.asarray(v, dtype=np.float64) for v in (X_train, y_train, X_eval)]
    if x.ndim != 2 or xe.ndim != 2 or x.shape[1] != xe.shape[1] or y.shape != (len(x), 2) or len(x) < 30 or len(xe) < 1:
        raise ValueError("Expected >=30 training rows, matching feature matrices, Nx2 targets")
    if not np.isfinite(y).all() or np.any(y <= 0):
        raise ValueError("Training targets must be finite and positive")
    if feature_names is not None and len(feature_names) != x.shape[1]:
        raise ValueError("feature_names do not match input width")
    if p["input_features"] is not None:
        if feature_names is None or len(set(feature_names)) != len(feature_names):
            raise ValueError("input_features requires unique feature_names")
        if any(name not in feature_names for name in p["input_features"]):
            raise ValueError("Unknown feature in input_features")
        p["_input_indices"] = [list(feature_names).index(n) for n in p["input_features"]]
        p["_network_names"] = p["input_features"]
    else:
        p["_input_indices"] = list(range(x.shape[1]))
        p["_network_names"] = list(feature_names) if feature_names is not None else None
    network_names = p["_network_names"]
    network_count = len(p["_input_indices"])
    if p["pair_count"] > network_count * (network_count - 1) // 2:
        raise ValueError("pair_count exceeds available input pairs")
    if p["pair_names"] is not None:
        if feature_names is None or len(set(feature_names)) != len(feature_names):
            raise ValueError("pair_names requires unique feature_names")
        if any(name not in network_names for pair in p["pair_names"] for name in pair):
            raise ValueError("Unknown feature in pair_names or feature excluded by input_features")
        p["_pair_indices"] = [(network_names.index(a), network_names.index(b)) for a, b in p["pair_names"]]
    else:
        p["_pair_indices"] = [(i, j) for i in range(network_count) for j in range(i)][:p["pair_count"]]
    indices = np.arange(len(x))
    inner_train, inner_stop = train_test_split(indices, test_size=p["inner_fraction"], random_state=int(seed), shuffle=True)
    torch.set_num_threads(1)
    with threadpool_limits(limits=1):
        _, inner = _stage(x[inner_train], y[inner_train], x[inner_stop], p, int(seed), feature_names, inner_train, stop_y=y[inner_stop])
        prediction, final = _stage(x, y, xe, p, int(seed), feature_names, indices, fixed_epochs=inner["best_epochs"])
    lower, upper = y.min(axis=0) * .2, y.max(axis=0) * 5.
    if not np.isfinite(prediction).all():
        raise FloatingPointError("Nonfinite final predictions")
    clipped = int(np.sum((prediction < lower) | (prediction > upper)))
    prediction = np.clip(prediction, lower, upper)
    final.update({"recipe": {k: v for k, v in p.items() if not k.startswith("_")},
        "actual_pair_indices": [list(v) for v in p["_pair_indices"]],
        "pair_definition": ("Train-standardized feature-product tokens; original and teacher column indices preserved"
            if p["family"] != "additive_neural" else
            "Product-preserving initialization plus trainable coordinate terms"
            if p["pair_mode"] == "product_augmented" else
            "Two-coordinate subnets with independent input weights; no label-based pair selection"
            if p["pair_mode"] == "bivariate" else
            "Subnets of fixed standardized feature products; no label-based pair selection"),
        "seed": int(seed), "inner": inner,
        "inner_train_indices": inner_train.tolist(), "inner_stop_indices": inner_stop.tolist(),
        "inner_train_indices_sha256": _digest(inner_train), "inner_stop_indices_sha256": _digest(inner_stop),
        "train_rows": len(x), "evaluation_rows": len(xe), "input_dimensions": x.shape[1],
        "fit_count": 2 + inner["teacher"].get("component_fit_count", 0) + final["teacher"].get("component_fit_count", 0),
        "evaluation_labels_used": False, "early_stopping": "inner training split only, followed by fresh full-training refit",
        "loss": "raw_target_normalized_MAE", "target_scope": p["target_scope"],
        "prediction_bounds": [lower.tolist(), upper.tolist()], "clipped_prediction_values": clipped,
        "runtime_seconds": time.perf_counter() - started,
        "scope_limit": "Inactive targets retain teacher prediction or training-coordinate mean; caller may preserve its frozen reference column."})
    return prediction, final

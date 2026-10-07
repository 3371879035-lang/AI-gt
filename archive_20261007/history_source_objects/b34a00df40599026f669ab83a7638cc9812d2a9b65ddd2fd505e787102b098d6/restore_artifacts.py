from __future__ import annotations

import base64
import hashlib
from pathlib import Path

ROOT = Path(__file__).resolve().parent
REPO_ROOT = ROOT.parents[1]

ARTIFACTS = {
    ROOT / "models/final_42.joblib.b64": (
        ROOT / "models/final_42.joblib",
        "c9535ce471a508dc5bb3d7dfdebc0eb14678a99dc45d36126264230f461e5e30",
    ),
    ROOT / "models/final_137.joblib.b64": (
        ROOT / "models/final_137.joblib",
        "95f69b051bbbc6a0a00b6587742cb528d749f97d379e74fa30771bc8bee0f945",
    ),
    ROOT / "models/final_271.joblib.b64": (
        ROOT / "models/final_271.joblib",
        "94f97bbf66880b88fcf401b7e4ea0a18c78d453f1324484e9af861c92df55a2f",
    ),
    ROOT / "data/source_train_v2.zip.b64": (
        ROOT / "data/source_train_v2.zip",
        "ff2638023a5aeaba75c98caf6f462c9793f79b2824fece478bc502a295ce585e",
    ),
    ROOT / "data/source_test_v2.zip.b64": (
        ROOT / "data/source_test_v2.zip",
        "fbd32a5f3c0568292821fd2974e10978bf262c73660abaebb6ea86e0f9a32eab",
    ),
    REPO_ROOT / "releases/round2_v2_96.2534/bf_tap_predict_round2_v2_ensemble.zip.b64": (
        REPO_ROOT / "releases/round2_v2_96.2534/bf_tap_predict_round2_v2_ensemble.zip",
        "d31382463450489d889f260147170c028d46cde5ec3c2b0a1738966d9918eb9a",
    ),
}

for encoded, (decoded, expected_sha) in ARTIFACTS.items():
    raw = base64.b64decode(encoded.read_text(encoding="ascii"))
    actual = hashlib.sha256(raw).hexdigest()
    if actual != expected_sha:
        raise RuntimeError(f"hash mismatch for {encoded}: {actual} != {expected_sha}")
    decoded.parent.mkdir(parents=True, exist_ok=True)
    decoded.write_bytes(raw)
    print(f"restored {decoded.relative_to(REPO_ROOT)} sha256={actual}")

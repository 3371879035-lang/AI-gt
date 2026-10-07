"""Archive this research round, including ignored runs, with verified hashes."""
from __future__ import annotations

import hashlib
import json
from datetime import datetime, timezone
from pathlib import Path
from zipfile import ZIP_DEFLATED, ZipFile


def digest(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def main() -> None:
    root = Path(__file__).resolve().parents[2]
    work = root / "work"
    names = [
        "structural_dream_20260927_r05",
        "structural_dream_20260927_r05_diagnostics",
        "structural_dream_20260927_r05_interaction",
        "structural_dream_20260927_r05_objective",
        "structural_dream_20260927_r05_stopping",
        "structural_dream_20260927_r06_exact",
        "structural_dream_20260927_r06_confirm",
    ]
    receipt = Path(__file__).with_name("ARCHIVE_RECEIPT.json")
    output = Path.home() / "Downloads" / "高炉午后结构探索_20260927.zip"
    if output.exists():
        raise FileExistsError(f"Refusing to overwrite an existing archive: {output}")
    files = [root / "README.md", root / "CURRENT_BEST.json"]
    for name in names:
        folder = work / name
        if not folder.is_dir():
            raise FileNotFoundError(folder)
        files.extend(
            p for p in folder.rglob("*")
            if p.is_file() and p != receipt
            and not {"__pycache__", ".pytest_cache"}.intersection(p.parts)
            and p.suffix != ".pyc"
        )
    manifest = {}
    with ZipFile(output, "x", ZIP_DEFLATED, compresslevel=6) as z:
        for p in sorted(files):
            data = p.read_bytes()
            name = p.relative_to(root).as_posix()
            z.writestr(name, data)
            manifest[name] = {"bytes": len(data), "sha256": digest(data)}
        z.writestr("ARCHIVE_MANIFEST.json", json.dumps({
            "created_utc": datetime.now(timezone.utc).isoformat(),
            "purpose": "Research evidence archive; not a competition submission",
            "limitations": "Original competition data and older cached artifacts are not bundled. Use with the repository and its existing inputs.",
            "files": manifest,
        }, ensure_ascii=False, indent=2))
    with ZipFile(output) as z:
        assert z.testzip() is None
        assert set(z.namelist()) == set(manifest) | {"ARCHIVE_MANIFEST.json"}
        for name, entry in manifest.items():
            data = z.read(name)
            assert len(data) == entry["bytes"]
            assert digest(data) == entry["sha256"]
            assert digest((root / name).read_bytes()) == entry["sha256"]
    result = {
        "path": str(output), "bytes": output.stat().st_size,
        "sha256": digest(output.read_bytes()), "source_files": len(manifest),
        "crc_verified": True, "all_member_and_source_hashes_verified": True,
        "includes_ignored_run_evidence": True, "competition_submission": False,
        "limitations": "Requires original data and earlier repository artifacts for reruns.",
    }
    receipt.write_text(json.dumps(result, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(result, ensure_ascii=False))


if __name__ == "__main__":
    main()

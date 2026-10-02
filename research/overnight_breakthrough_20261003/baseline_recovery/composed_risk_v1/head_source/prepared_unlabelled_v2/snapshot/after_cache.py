"""One finite cache-to-head handoff call; no waiting loop or head launch."""
from __future__ import annotations
import argparse
import json
from pathlib import Path

HERE = Path(__file__).resolve().parent


def after_cache(cache_session, output_root):
    session = Path(cache_session).resolve()
    # Do not import model code, open FIT capsules or create output when absent.
    if not session.exists() or not session.with_name("READY.json").exists() or not session.with_name("COMPLETED.json").exists():
        return dict(status="SOURCE_PREPARED_WAITING_CACHE_READY", jobs_prepared=0,
                    official_FIT_opened=False, head_optimizer_started=False,
                    no_wait_loop=True, no_head_launch=True)
    from head_prepare import prepare
    return prepare(session, output_root)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--prepare-only", action="store_true", required=True,
                        help="Perform finite gates/config preparation only; never launch a head")
    parser.add_argument("--cache-session", type=Path, default=HERE.parent / "SESSION.json")
    parser.add_argument("--output-root", type=Path, default=HERE / "prepared_unlabelled_v2")
    args = parser.parse_args()
    print(json.dumps(after_cache(args.cache_session, args.output_root), ensure_ascii=False))

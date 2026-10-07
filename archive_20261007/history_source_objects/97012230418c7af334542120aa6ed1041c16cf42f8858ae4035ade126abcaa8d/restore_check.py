"""Fresh-process persistence check for controller state and next-action identity."""
from __future__ import annotations
import argparse, json
from controller import FeedbackController

def main() -> None:
    ap = argparse.ArgumentParser(); ap.add_argument("--state", required=True); a = ap.parse_args()
    c = FeedbackController.load(a.state); before = c.state_hash(); actions = c.propose(int(c.state["step"]), 2)
    print(json.dumps({"status": c.state["status"], "state_hash": before,
                      "action_ids": [x["action_id"] for x in actions],
                      "all_reference_state": all(x["state_before"] == before for x in actions)}, ensure_ascii=False))
if __name__ == "__main__": main()


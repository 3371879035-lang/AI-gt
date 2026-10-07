import datetime
import json
import os
import pathlib
import psutil
import subprocess
import sys

H = pathlib.Path(__file__).resolve().parent
R = H.parents[3]
GRAPH = H.parents[1]
sys.path.insert(0, str(H))
import anchor_common as c

def main():
    p = c.primitives()
    ledger_home = R / "runtime" / "OWNED_START_RESERVATIONS"
    ledger_path = ledger_home / "LEDGER.json"
    settings = c.profile()
    helper_identity = c.identity(H / "replay_controller.py")
    launcher = p["reservations.py"].Launcher(
        ledger_home,
        c.lookup,
        lambda: (c.free(), psutil.cpu_percent(interval=0.15) * (os.cpu_count() or 1) / 100.0),
        helper_identity,
        cpu_cap=settings["total_cpu_cap"],
        minimum_gib=settings["preimport_min_gib"],
        reserve_gib=settings["runtime_reserve_gib"],
    )
    with p["reservations.py"].kernel_lock(ledger_home):
        ledger = json.loads(ledger_path.read_text("utf-8")) if ledger_path.exists() else {"schema": "root_owned_launch_v1", "entries": []}
        outstanding_gib, pending_native = launcher.outstanding(ledger)
        free_gib, busy_cores = launcher.resources()
    script = H / "replay_controller.py"
    active = []
    for proc in psutil.process_iter(["pid", "cmdline"]):
        try:
            if str(script) in (proc.info.get("cmdline") or []):
                ident = c.lookup(proc.info["pid"])
                if ident:
                    active.append(ident)
        except (psutil.NoSuchProcess, psutil.AccessDenied):
            pass
    start_marker = H / "REPLAY_START.json"
    launch_receipt = H / "ROOT_LAUNCH_RECEIPT.json"
    cap = min(os.cpu_count() or 1, settings["total_cpu_cap"])
    resource_pass = (
        free_gib >= settings["preimport_min_gib"]
        and free_gib - outstanding_gib - 1.4 >= settings["runtime_reserve_gib"]
        and busy_cores + pending_native + 1 <= cap
    )
    stamp = datetime.datetime.now(datetime.timezone.utc).strftime("%Y%m%dT%H%M%S%fZ")
    obs = {
        "observed_utc": datetime.datetime.now(datetime.timezone.utc).isoformat(),
        "free_gib": free_gib,
        "busy_cores": busy_cores,
        "outstanding_gib": outstanding_gib,
        "pending_native": pending_native,
        "resource_pass": resource_pass,
        "existing_start_marker": start_marker.exists(),
        "existing_launch_receipt": launch_receipt.exists(),
        "matching_controller_identities": active,
        "new_fit_calls": 0,
        "scope": "one outer precheck before controller START; inner reservation remeasures",
    }
    c.write(H / ("ROOT_PRE_ADMISSION_" + stamp + ".json"), obs, exclusive=True)
    if not resource_pass or active or start_marker.exists() or launch_receipt.exists():
        obs["status"] = "DEFERRED_OR_EXISTING_NO_LAUNCH"
        print(json.dumps(obs, ensure_ascii=False))
        return 0
    log = H / "ROOT_REPLAY_CONTROLLER.log"
    with log.open("x", encoding="utf-8") as out:
        cmd = [sys.executable, "-X", "utf8", "-B", str(script), "--replay"]
        child = subprocess.Popen(cmd, stdout=out, stderr=subprocess.STDOUT,
                                 creationflags=getattr(subprocess, "CREATE_NO_WINDOW", 0), cwd=str(H))
        ident = c.lookup(child.pid)
        if not ident or ident["cmdline"] != cmd:
            raise RuntimeError("controller identity mismatch")
        receipt = {
            "launched_utc": datetime.datetime.now(datetime.timezone.utc).isoformat(),
            "identity": ident,
            "pre_admission": obs,
            "command": cmd,
            "log": str(log),
            "scope": "finite two-stage zero-fit replay",
            "no_auto_retry": True,
        }
        c.write(launch_receipt, receipt, exclusive=True)
    obs["status"] = "ADMITTED_AND_LAUNCHED"
    obs["actual_controller_launched"] = True
    obs["pid"] = child.pid
    print(json.dumps(obs, ensure_ascii=False))

if __name__ == "__main__":
    main()

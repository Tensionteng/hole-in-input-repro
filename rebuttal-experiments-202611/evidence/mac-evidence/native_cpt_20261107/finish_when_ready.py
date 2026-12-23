"""Leave the paired CPT evaluation and final aggregation on the remote host."""
from datetime import datetime, timezone
import json
from pathlib import Path
import subprocess
import sys
import time

ROOT = Path(__file__).resolve().parent
pair_pid = int(sys.argv[1])


def status(state, **details):
    item = dict(state=state, utc=datetime.now(timezone.utc).isoformat(), **details)
    (ROOT / "monitor_status.json").write_text(json.dumps(item, indent=2) + "\n")
    print(json.dumps(item), flush=True)


try:
    status("waiting_for_paired_training_and_evaluation", pair_pid=pair_pid)
    while not (ROOT / "PAIR_COMPLETE.json").exists():
        cmdline = Path(f"/proc/{pair_pid}/cmdline")
        if not cmdline.exists() or b"run_pair.py" not in cmdline.read_bytes():
            raise RuntimeError("Paired job ended before PAIR_COMPLETE; inspect pair.log and lane logs.")
        time.sleep(30)
    status("aggregating")
    subprocess.run([sys.executable, "aggregate.py", str(ROOT.parent / "s12558_gift")],
                   cwd=ROOT, check=True)
    status("complete", report=str(ROOT / "RESULTS.md"), summary=str(ROOT / "summary.json"))
except Exception as exc:
    status("failed", error=str(exc))
    raise

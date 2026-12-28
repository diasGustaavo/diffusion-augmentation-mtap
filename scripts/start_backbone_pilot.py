"""Start/resume the bounded GPU pilot independently of the terminal."""
from pathlib import Path
import subprocess
import sys

workspace = Path(__file__).resolve().parent.parent
plan = Path("/home/guga/backbone_extension_plan")
plan.mkdir(exist_ok=True)
with (plan / "supervisor.log").open("a") as log:
    process = subprocess.Popen(
        [sys.executable, str(workspace / "scripts/supervise_backbone_pilot.py")],
        cwd=workspace, stdout=log, stderr=subprocess.STDOUT,
        stdin=subprocess.DEVNULL, start_new_session=True,
    )
print(f"Pilot supervisor PID: {process.pid}; progress: {plan / 'status.json'}")

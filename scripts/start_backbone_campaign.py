"""Detach the calibrated backbone campaign; output-volume writes need approval."""
from pathlib import Path
import subprocess
import sys

workspace = Path(__file__).resolve().parent.parent
control = Path("/home/guga/backbone_extension_plan")
control.mkdir(exist_ok=True)
with (control / "campaign_supervisor.log").open("a") as log:
    process = subprocess.Popen(
        [sys.executable, str(workspace / "scripts/run_backbone_campaign.py"), *sys.argv[1:]],
        cwd=workspace, stdout=log, stderr=subprocess.STDOUT,
        stdin=subprocess.DEVNULL, start_new_session=True,
    )
print(f"Campaign supervisor PID: {process.pid}; status: {control / 'campaign_status.json'}")

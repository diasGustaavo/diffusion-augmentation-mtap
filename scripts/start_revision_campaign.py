"""Detach the MTAP R2 revision supervisor (frozen plan must exist)."""
from pathlib import Path
import subprocess
import sys

root = Path(__file__).resolve().parent.parent
control = Path('/home/guga/revision_mtap_20261207')
if not (control / 'plan.json').is_file():
    raise SystemExit('Prepare the frozen plan first (run_revision_campaign.py --prepare-only)')
with (control / 'supervisor.log').open('a') as log:
    process = subprocess.Popen([sys.executable, str(root / 'scripts/run_revision_campaign.py')],
        cwd=root, stdin=subprocess.DEVNULL, stdout=log, stderr=subprocess.STDOUT, start_new_session=True)
print(f'Revision supervisor PID: {process.pid}; status: {control / "status.json"}')

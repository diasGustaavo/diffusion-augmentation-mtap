"""Detach the supplementary seed campaign, using its frozen plan and GPU lock."""
from pathlib import Path
import subprocess
import sys

root = Path(__file__).resolve().parent.parent
control = Path('/home/guga/seed_robustness_20261009')
if not (control / 'plan.json').is_file():
    raise SystemExit('Prepare and verify the frozen plan before starting the queue')
with (control / 'supervisor.log').open('a') as log:
    process = subprocess.Popen([sys.executable, str(root / 'scripts/run_seed_robustness.py')],
        cwd=root, stdin=subprocess.DEVNULL, stdout=log, stderr=subprocess.STDOUT, start_new_session=True)
print(f'Seed-study supervisor PID: {process.pid}; status: {control / "status.json"}')

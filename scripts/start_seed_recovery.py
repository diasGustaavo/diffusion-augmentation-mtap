"""Start the frozen seed study with bounded CUDA recovery."""
from pathlib import Path
import subprocess
import sys

root = Path(__file__).resolve().parent.parent
control = Path('/home/guga/seed_robustness_20261009')
with (control / 'recovery.log').open('a') as log:
    process = subprocess.Popen([sys.executable, str(root / 'scripts/supervise_seed_recovery.py')],
        cwd=root, stdin=subprocess.DEVNULL, stdout=log, stderr=subprocess.STDOUT, start_new_session=True)
print(f'Recovery supervisor PID: {process.pid}; state: {control / "recovery_state.json"}')

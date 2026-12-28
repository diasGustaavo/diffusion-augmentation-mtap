import json, subprocess, sys
from pathlib import Path
sys.path.insert(0, '/home/guga/diffusion-augmentation-mtap/scripts')
from run_publication_jobs import tensorflow_gpu_environment
PY = Path('/home/guga/masters/.venv_tf/bin/python')
env = tensorflow_gpu_environment(PY)
env['CUDA_VISIBLE_DEVICES'] = '0'
env['TF_FORCE_GPU_ALLOW_GROWTH'] = 'true'
for campaign, control in (('seeds', '/home/guga/seed_robustness_20261009'), ('revision', '/home/guga/revision_mtap_20261207')):
    for job in json.loads(Path(control, 'plan.json').read_text())['jobs']:
        if Path(control, 'test_inference', job['id'], 'result.json').exists():
            continue
        rc = subprocess.call([str(PY), 'test_inference.py', campaign, job['id']],
                             cwd='/home/guga/dissertacao-mestrado/mtap_revision/analysis', env=env)
        print(f'[{campaign}] {job["id"]} rc={rc}', flush=True)

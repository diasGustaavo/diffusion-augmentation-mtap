import subprocess, sys
from pathlib import Path
sys.path.insert(0, '/home/guga/diffusion-augmentation-mtap/scripts')
from run_publication_jobs import tensorflow_gpu_environment
PY = Path('/home/guga/masters/.venv_tf/bin/python')
env = tensorflow_gpu_environment(PY)
env.update(CUDA_VISIBLE_DEVICES='0', TF_FORCE_GPU_ALLOW_GROWTH='true')
code = ("import sys; sys.argv=['test_inference.py','revision',sys.argv[1]]; "
        "sys.path.insert(0,'/home/guga/diffusion-augmentation-mtap'); import revision_extension; "
        "exec(open('test_inference.py').read())")
import json
for job in json.loads(Path('/home/guga/revision_mtap_ext_20261218/plan.json').read_text())['jobs']:
    if Path('/home/guga/revision_mtap_ext_20261218/test_inference', job['id'], 'result.json').exists():
        continue
    rc = subprocess.call([str(PY), '-c', code, job['id']], cwd='/home/guga/dissertacao-mestrado/mtap_revision/analysis', env=env)
    print(job['id'], 'rc=', rc, flush=True)

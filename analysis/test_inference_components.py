"""Frozen test inference for the caption-only / reference-only ablations (same checks as test_inference.py).

Usage: python test_inference_components.py [variant_dataset ...]   (default: every completed plan)
One plan per (variant, dataset) lives in /home/guga/revision_ablation_components/<variant>_<dataset>/;
records come from the ablation cells through ablation_promptonly.patched_load_records.
"""
import sys
from pathlib import Path

sys.path.insert(0, '/home/guga/diffusion-augmentation-mtap')
import ablation_promptonly as ab
import revision_protocol
import revision_training

revision_training.load_records = ab.patched_load_records
BASE = Path('/home/guga/revision_ablation_components')
names = sys.argv[1:] or sorted(p.name for p in BASE.iterdir() if (p / 'plan.json').exists())
source = (Path(__file__).parent / 'test_inference.py').read_text()
for name in names:
    revision_protocol.CONTROL = BASE / name
    sys.argv = ['test_inference.py', 'revision']
    print('==', name, flush=True)
    exec(compile(source, 'test_inference.py', 'exec'))

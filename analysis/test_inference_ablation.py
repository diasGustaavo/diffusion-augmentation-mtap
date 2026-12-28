"""Frozen test inference for the prompt-only ablation (same checks as test_inference.py).

Reuses test_inference.py with the ablation plan: records come from the prompt-only cells
(ablation_promptonly.patched_load_records); the plan already records the combined policy.
"""
import json
import sys
from pathlib import Path

sys.path.insert(0, '/home/guga/diffusion-augmentation-mtap')
import ablation_promptonly as ab
import revision_protocol
import revision_training

revision_training.load_records = ab.patched_load_records
revision_protocol.CONTROL = ab.CONTROL
sys.argv = ['test_inference.py', 'revision']
source = (Path(__file__).parent / 'test_inference.py').read_text()
exec(compile(source, 'test_inference.py', 'exec'))

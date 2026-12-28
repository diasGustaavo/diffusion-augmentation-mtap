"""Seed extension of the MTAP R2 revision campaign (queued 2026-12-18, after the 58-job queue).

Adds training seeds 43 and 44 to the groups that only had seed 42 (baselines and
ImageNet-pretrained), so that every reviewer-requested comparison has three seeds.
Everything else (heads, splits, generators, optimiser, policies, step matching, code) is the
frozen revision_protocol; only CONTROL/OUTPUT and the job list differ. Order = priority:
  tier 1  MixUp, CutMix, AugMix (cheap)              ~23 h
  tier 2  ImageNet-pretrained, architecture          ~32 h
  tier 3  RandAugment real + generative+RandAugment  ~105 h (fills remaining GPU time)
Usage: python revision_extension.py [--prepare-only]
"""
import fcntl
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT))
import revision_protocol as protocol
import scripts.run_revision_campaign as supervisor

CONTROL = Path('/home/guga/revision_mtap_ext_20261218')
OUTPUT = Path('/mnt/a/revision_mtap_ext_20261218')
SEEDS = (43, 44)


def job_specs():
    R = protocol.STEP_REPEAT
    specs = []
    for seed in SEEDS:
        for dataset in ('architecture', 'generalist'):
            specs += [('baselines', dataset, 'real_only', p, R, False, seed, f'real_{p}_stepmatched')
                      for p in ('mixup', 'cutmix', 'augmix')]
    for seed in SEEDS:
        specs += [('pretrained', 'architecture', cell, 'native', 1, True, seed, f'{cell}_imagenet')
                  for cell in protocol.MAIN_CELLS]
    for seed in SEEDS:
        for dataset in ('architecture', 'generalist'):
            specs.append(('baselines', dataset, 'real_only', 'randaugment', R, False, seed,
                          'real_randaugment_stepmatched'))
    for seed in SEEDS:
        for dataset in ('architecture', 'generalist'):
            specs.append(('baselines', dataset, 'generative_lora_10to1', 'randaugment', 1, False, seed,
                          'generative_lora_10to1_randaugment'))
    return specs


protocol.CONTROL, protocol.OUTPUT, protocol.job_specs = CONTROL, OUTPUT, job_specs
supervisor.CONTROL, supervisor.OUTPUT = CONTROL, OUTPUT

if __name__ == '__main__':
    plan = protocol.prepare()
    print(f'{CONTROL / "plan.json"}: {len(plan["jobs"])} jobs')
    if '--prepare-only' in sys.argv:
        for job in plan['jobs']:
            print(' ', job['id'])
        raise SystemExit
    with (CONTROL / '.lock').open('a') as lock, Path('/home/guga/backbone_extension_plan/.campaign.lock').open('a') as other:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        fcntl.flock(other, fcntl.LOCK_EX | fcntl.LOCK_NB)
        supervisor.execute(plan)

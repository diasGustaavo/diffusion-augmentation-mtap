"""Class-prompt-only FLUX.2 [klein] generation for the MTAP R2 ablation (runs on Windows).

Usage: python gen_promptonly.py <dataset> [--check-only]
Reads jobs_<dataset>.json, submits one text-to-image graph per job to the local ComfyUI API
(no Florence-2 caption, no reference latent, no LoRA), waits for the image and records
job_id -> output filename in state_<dataset>.json (atomic, resumable).
Exit codes: 0 done, 3 server unreachable, 4 generation error.
"""
import json
import os
import sys
import time
import urllib.error
import urllib.request
import uuid
from pathlib import Path

API = 'http://127.0.0.1:8000'
HERE = Path(__file__).resolve().parent
NODES = ('CLIPLoader', 'UNETLoader', 'VAELoader', 'CLIPTextEncode', 'FluxGuidance', 'BasicGuider',
         'RandomNoise', 'KSamplerSelect', 'Flux2Scheduler', 'EmptyFlux2LatentImage',
         'SamplerCustomAdvanced', 'VAEDecode', 'SaveImage')


def call(path, payload=None, timeout=30):
    data = json.dumps(payload).encode() if payload is not None else None
    req = urllib.request.Request(API + path, data=data, headers={'Content-Type': 'application/json'})
    with urllib.request.urlopen(req, timeout=timeout) as resp:
        return json.loads(resp.read())


def graph(job):
    return {
        '75': {'class_type': 'CLIPLoader', 'inputs': {'clip_name': 'qwen_3_8b_fp8mixed.safetensors', 'type': 'flux2', 'device': 'default'}},
        '76': {'class_type': 'UNETLoader', 'inputs': {'unet_name': 'flux-2-klein-9b-fp8.safetensors', 'weight_dtype': 'default'}},
        '10': {'class_type': 'VAELoader', 'inputs': {'vae_name': 'flux2-vae.safetensors'}},
        '6': {'class_type': 'CLIPTextEncode', 'inputs': {'text': job['prompt'], 'clip': ['75', 0]}},
        '26': {'class_type': 'FluxGuidance', 'inputs': {'guidance': job['guidance'], 'conditioning': ['6', 0]}},
        '22': {'class_type': 'BasicGuider', 'inputs': {'model': ['76', 0], 'conditioning': ['26', 0]}},
        '25': {'class_type': 'RandomNoise', 'inputs': {'noise_seed': job['seed']}},
        '16': {'class_type': 'KSamplerSelect', 'inputs': {'sampler_name': 'euler'}},
        '48': {'class_type': 'Flux2Scheduler', 'inputs': {'steps': job['steps'], 'width': 1024, 'height': 1024}},
        '47': {'class_type': 'EmptyFlux2LatentImage', 'inputs': {'width': 1024, 'height': 1024, 'batch_size': 1}},
        '13': {'class_type': 'SamplerCustomAdvanced', 'inputs': {'noise': ['25', 0], 'guider': ['22', 0], 'sampler': ['16', 0],
                                                                'sigmas': ['48', 0], 'latent_image': ['47', 0]}},
        '8': {'class_type': 'VAEDecode', 'inputs': {'samples': ['13', 0], 'vae': ['10', 0]}},
        '88': {'class_type': 'SaveImage', 'inputs': {'filename_prefix': job['prefix'], 'images': ['8', 0]}},
    }


def wait_server(limit=900):
    start = time.time()
    while time.time() - start < limit:
        try:
            call('/system_stats', timeout=10)
            return True
        except Exception:
            time.sleep(10)
    return False


def main():
    dataset = sys.argv[1]
    if not wait_server():
        print('server unreachable', flush=True)
        return 3
    info = call('/object_info', timeout=120)
    missing = [n for n in NODES if n not in info]
    if missing:
        print('missing nodes', missing, flush=True)
        return 4
    if '--check-only' in sys.argv:
        print('object_info ok for', NODES, flush=True)
        return 0
    jobs = json.loads((HERE / f'jobs_{dataset}.json').read_text())
    state_path = HERE / f'state_{dataset}.json'
    state = json.loads(state_path.read_text()) if state_path.exists() else {}
    client = str(uuid.uuid4())
    for k, job in enumerate(jobs, 1):
        if job['job_id'] in state:
            continue
        started = time.time()
        try:
            response = call('/prompt', {'prompt': graph(job), 'client_id': client}, timeout=60)
        except urllib.error.HTTPError as err:
            print('rejected', job['job_id'], err.read()[:500], flush=True)
            return 4
        except Exception as err:
            print('post failed', err, flush=True)
            return 3
        pid = response['prompt_id']
        filename = None
        while filename is None:
            time.sleep(3)
            try:
                hist = call(f'/history/{pid}', timeout=30)
            except Exception:
                if time.time() - started > 1200:
                    return 3
                continue
            if pid in hist:
                entry = hist[pid]
                if entry.get('status', {}).get('status_str') == 'error':
                    print('execution error', job['job_id'], json.dumps(entry.get('status'))[:800], flush=True)
                    return 4
                images = entry.get('outputs', {}).get('88', {}).get('images', [])
                if images:
                    filename = os.path.join(images[0].get('subfolder', ''), images[0]['filename'])
            elif time.time() - started > 1200:
                print('timeout', job['job_id'], flush=True)
                return 3
        state[job['job_id']] = filename
        tmp = state_path.with_suffix('.tmp')
        tmp.write_text(json.dumps(state))
        os.replace(tmp, state_path)
        print(f'{dataset} {len(state)}/{len(jobs)} {job["job_id"]} {time.time() - started:.0f}s', flush=True)
    return 0


if __name__ == '__main__':
    sys.exit(main())

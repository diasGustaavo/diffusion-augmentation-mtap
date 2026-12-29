"""Figure of uncurated synthetic samples (Reviewer #2, comment 3).

Draws generation slots with a fixed seed (numpy default_rng(0)) from the complete 10:1 pools; no
image is selected by hand. Each panel shows the paired outputs of the same reference and slot with
and without LoRA. Only synthetic images are shown, because the real references (architecture
photographs and ILSVRC validation images) lack documented reproduction rights; their file names are
written to synthetic_samples.json. Writes ../manuscript/r2/generated_revision/samples_{architecture,generalist}.jpg
and samples.json (the drawn slot ids).
"""
import json
from pathlib import Path

import numpy as np
from PIL import Image

HERE = Path(__file__).parent
OUT = HERE.parent / 'manuscript' / 'r2' / 'generated_revision'
CELLS = Path('/home/guga/publication_v4_cells')
THUMB = 224
NAMES = {'barroco': 'Baroque', 'ecleticos': 'Eclectic', 'modernistas': 'Modernist',
         'neoclassico': 'Neoclassical', 'neogotica': 'Neo-Gothic'}


def pool(ds, cell):
    root = CELLS / ds / cell
    m = json.loads((root / 'lineage_manifest.json').read_text())
    slot = {r['generation_id']: r['generation_slot_id'] for r in m['generation_runs']}
    return {slot[r['generation_id']]: r for r in m['records'] if r['role'] == 'synthetic'}, root


def thumb(path):
    im = Image.open(path).convert('RGB')
    w, h = im.size
    s = min(w, h)
    im = im.crop(((w - s) // 2, (h - s) // 2, (w - s) // 2 + s, (h - s) // 2 + s))
    return im.resize((THUMB, THUMB), Image.LANCZOS)


def grid(rows, path):
    pad = 6
    cols = max(len(r) for r in rows)
    canvas = Image.new('RGB', (cols * (THUMB + pad) + pad, len(rows) * (THUMB + pad) + pad), 'white')
    for i, row in enumerate(rows):
        for j, im in enumerate(row):
            canvas.paste(im, (pad + j * (THUMB + pad), pad + i * (THUMB + pad)))
    canvas.save(path, quality=88)


rng = np.random.default_rng(0)
drawn = {}
for ds, per_class in (('architecture', 2), ('generalist', 1)):
    lora, root_l = pool(ds, 'generative_lora_10to1')
    nolora, root_n = pool(ds, 'generative_no_lora_10to1')
    classes = sorted({r['class_name'] for r in lora.values()})
    rows, picks = [], []
    for c in classes:
        slots = sorted(s for s, r in lora.items() if r['class_name'] == c)
        chosen = list(rng.choice(slots, size=per_class, replace=False))
        row = []
        for s in chosen:
            row += [thumb(root_l / lora[s]['path']), thumb(root_n / nolora[s]['path'])]
            picks.append({'class': c, 'slot': s, 'reference_file': Path(lora[s]['source_path']).name,
                          'with_lora': lora[s]['path'], 'without_lora': nolora[s]['path']})
        rows.append(row)
    if ds == 'generalist':  # two classes per row: 5 rows x 4 panels
        rows = [rows[i] + rows[i + 1] for i in range(0, len(rows), 2)]
    grid(rows, OUT / f'samples_{ds}.jpg')
    drawn[ds] = {'classes': [NAMES.get(c, c.split(' - ')[-1]) for c in classes], 'slots': picks}
(OUT / 'samples.json').write_text(json.dumps(drawn, indent=1))
(HERE / 'synthetic_samples.json').write_text(json.dumps(drawn, indent=1))  # released with the data record
print({k: v['classes'] for k, v in drawn.items()})

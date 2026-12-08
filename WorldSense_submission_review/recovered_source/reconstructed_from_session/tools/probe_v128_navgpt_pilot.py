"""Small, resumable NavGPT pilot using only competition-permitted initial views.

Run with the isolated NavGPT runtime and a completed, verified checkpoint.
Predictions are exploratory; this script does not modify any submission.
"""
import io
import json
import time
import zipfile
from pathlib import Path

import torch
from PIL import Image
import navgpt.vla.agent as agent_module

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / 'reports/v128_navgpt_pilot_predictions.json'
MODEL = ROOT / '.cache/model_weights/navgpt3-4b'


def main():
    assert (MODEL / 'provenance.json').exists(), 'Checkpoint download has not completed verification'
    assert torch.backends.mps.is_available(), 'Run with access to the Apple GPU'
    data = json.loads((ROOT / 'spatialforge_v15/assets/validation_baseline.json').read_text())
    # Selection uses tuning examples only, one per scene, fixed before inference.
    rows, seen = [], set()
    for row, is_tune in zip(data['rows'], data['tune']):
        if is_tune and row['group'] not in seen:
            seen.add(row['group'])
            rows.append(row)
        if len(rows) == 32:
            break
    wanted = {r['id'] for r in rows}
    images = {}
    for path in sorted((ROOT / 'SpatialForge_v11_fresh/raw_parts/val_seen').glob('*.zip')):
        with zipfile.ZipFile(path) as archive:
            for part in json.loads(archive.read('_manifest.json'))['parts']:
                rid = part['parent'].rsplit('/', 1)[-1]
                if part['name'] == '0.jpg' and rid in wanted:
                    images[rid] = archive.read(part['key'])
    assert set(images) == wanted, 'Some initial views are missing'
    old_loader = agent_module.load_from_pretrained
    def load_mps(path, **kwargs):
        return old_loader(path, device='mps', dtype=torch.float16, **kwargs)
    agent_module.load_from_pretrained = load_mps
    agent = agent_module.NavGPTVLA(str(MODEL), view_num=1, frame_cache='on_demand',
                                  max_sample_size=1, codec_enabled=False)
    output = json.loads(OUT.read_text()) if OUT.exists() else {}
    start = time.monotonic()
    for row in rows:
        if row['id'] in output:
            continue
        agent.reset()
        with Image.open(io.BytesIO(images[row['id']])) as img:
            agent.observe_history([img.convert('RGB')])
        result = agent.predict_inference(row['instruction'])
        output[row['id']] = result
        temp = OUT.with_suffix('.tmp')
        temp.write_text(json.dumps(output))
        temp.replace(OUT)
        print('Pilot predictions', len(output), '/', len(rows), 'elapsed_s', round(time.monotonic()-start), flush=True)


if __name__ == '__main__':
    main()

"""Download only the compact policy officially released by the OmniVLA authors."""
import hashlib,json
from pathlib import Path
import requests
ROOT=Path(__file__).resolve().parents[1]
def main():
    destination=ROOT/'.cache/model_weights/omnivla-edge.pth';url='https://huggingface.co/NHirose/omnivla-edge/resolve/main/omnivla-edge.pth'
    if not destination.exists():
        tmp=destination.with_suffix('.download')
        with requests.get(url,stream=True,timeout=(30,60)) as response:
            response.raise_for_status();total=0
            with tmp.open('wb') as f:
                for chunk in response.iter_content(4*1024*1024):
                    f.write(chunk);total+=len(chunk)
                    if total%(40*1024*1024)<4*1024*1024:print('Official OmniVLA-edge download MB',round(total/1e6,1),flush=True)
        assert tmp.stat().st_size==434276465;tmp.replace(destination)
    provenance=dict(repository='https://github.com/NHirose/OmniVLA',weights=url,sha256=hashlib.sha256(destination.read_bytes()).hexdigest(),bytes=destination.stat().st_size)
    destination.with_suffix('.provenance.json').write_text(json.dumps(provenance,indent=2));print(provenance,flush=True)
if __name__=='__main__':main()

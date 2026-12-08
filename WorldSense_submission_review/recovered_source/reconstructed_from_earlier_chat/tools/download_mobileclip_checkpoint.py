"""Download the public checkpoint over bounded HTTP when Xet transfer stalls."""
import hashlib,os,shlex,signal,subprocess,sys,time
from pathlib import Path
import requests
ROOT=Path(__file__).resolve().parents[1]
EXPECTED='ab91a1a0c4330d6b1913e24d5035dfdea15423316aaec649610c6b1c6ddd0e95'

def checksum(path):
    h=hashlib.sha256()
    with open(path,'rb') as f:
        for b in iter(lambda:f.read(4*1024**2),b''):h.update(b)
    return h.hexdigest()

def main():
    # Stop only the old instance of this exact feature-preparation script.
    output=subprocess.check_output(['ps','-axo','pid=,command='],text=True)
    for line in output.splitlines():
        parts=line.strip().split(None,1)
        if len(parts)!=2:continue
        pid=int(parts[0])
        try:args=shlex.split(parts[1])
        except ValueError:continue
        if pid!=os.getpid() and len(args)>=2 and Path(args[0]).name.lower() in ['python','python3','python3.10'] and args[-1] in ['tools/prepare_mobileclip_navigation.py',str(ROOT/'tools/prepare_mobileclip_navigation.py')]:
            os.kill(pid,signal.SIGTERM);print('Stopped stalled encoder download process',pid,flush=True)
    path=ROOT/'.cache/model_weights/mobileclip2_s0.safetensors';path.parent.mkdir(parents=True,exist_ok=True)
    if not path.exists() or checksum(path)!=EXPECTED:
        revision=(ROOT/'.cache/model_weights/models--timm--MobileCLIP2-S0-OpenCLIP/refs/main').read_text().strip()
        url=f'https://huggingface.co/timm/MobileCLIP2-S0-OpenCLIP/resolve/{revision}/open_clip_model.safetensors?download=1&worldnav_retry={int(time.time())}'
        tmp=path.with_suffix('.download');size=0;started=time.monotonic()
        with requests.get(url,headers={'Accept-Encoding':'identity'},stream=True,timeout=(30,60)) as response:
            response.raise_for_status()
            with tmp.open('wb') as f:
                for b in response.iter_content(1024**2):
                    f.write(b);size+=len(b)
                    assert time.monotonic()-started<1800,'Bounded public download exceeded 30 minutes.'
                    if size//(32*1024**2)!=(size-len(b))//(32*1024**2):print('Checkpoint MiB',round(size/1024**2),flush=True)
        assert checksum(tmp)==EXPECTED,'Public checkpoint checksum mismatch; existing files retained.'
        tmp.replace(path)
    print('Verified public checkpoint',path,flush=True)
    env=os.environ.copy();env['HF_HUB_DISABLE_IMPLICIT_TOKEN']='1';env['HF_HUB_DISABLE_XET']='1'
    subprocess.run([sys.executable,str(ROOT/'tools/prepare_mobileclip_navigation.py')],cwd=ROOT,env=env,check=True)

if __name__=='__main__':main()

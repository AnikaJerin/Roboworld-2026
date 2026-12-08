"""Run the experimental replacement pipeline for the recorded official test ZIP.

Prepared caches are keyed to the single verified test archive below. This is a
newly trained experiment, not the original submission-time pipeline.
"""
import argparse,hashlib,os,shutil,subprocess,sys
import torch
from pathlib import Path

ROOT=Path(__file__).resolve().parent
EXPECTED='b3695147c342d3a767ed631b4fd764caf8dbc614dcb43a7cfacfbe96755a212f'

def digest(path):
    h=hashlib.sha256()
    with path.open('rb') as f:
        while block:=f.read(1024*1024):h.update(block)
    return h.hexdigest()

def main():
    p=argparse.ArgumentParser();p.add_argument('--test-zip',type=Path,required=True);args=p.parse_args();source=args.test_zip.resolve();assert source.is_file() and digest(source)==EXPECTED,'Test archive differs from the verified official input; existing caches cannot safely be reused.'
    seed=ROOT/'assets/runtime_seed/cache';
    if seed.exists():shutil.copytree(seed,ROOT/'.cache',dirs_exist_ok=True)
    cache=ROOT/'.cache';cache.mkdir(exist_ok=True);link=cache/'worldnav_test.zip'
    if link.exists():assert digest(link)==EXPECTED,'The existing test input has a different hash.'
    else:link.symlink_to(source)
    env=dict(os.environ);env['PYTHONPATH']=str(ROOT)
    commands=[['tools.rebuild_test_navigation_inputs'],['tools.rebuild_test_instruction_gate'],['tools.infer_test_router'],['tools.rebuild_test_omnivla','--test','--batch-size','64'],['tools.rebuild_highres_test_inputs','--base','--test'],['tools.rebuild_test_vehicle_pictures'],['tools.rebuild_test_depth_features','--domain','test-vehicle','--device','mps' if torch.backends.mps.is_available() else 'cpu'],['tools.rebuild_vehicle_anchor'],['tools.infer_from_rebuilt_features']]
    for args in commands:
        print('Running',*args,flush=True);subprocess.run([sys.executable,'-m',*args],cwd=ROOT,env=env,check=True)
    print('Prediction file:',ROOT/'roboworld/full_input_experiment.json',flush=True)

if __name__=='__main__':main()

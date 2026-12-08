"""Run the full-data paired grounding comparison, retaining all existing submissions."""
import subprocess,sys
from pathlib import Path
ROOT=Path(__file__).resolve().parents[1]

def main():
    stages=[['tools.prepare_mobileclip_navigation','--limit','0','--images-only'],['tools.prepare_mobileclip_tokens'],['tools.probe_mobileclip_word_grounding']]
    for args in stages:
        print('Starting',args[0],flush=True)
        subprocess.run([sys.executable,'-m',*args],cwd=ROOT,check=True)

if __name__=='__main__':main()

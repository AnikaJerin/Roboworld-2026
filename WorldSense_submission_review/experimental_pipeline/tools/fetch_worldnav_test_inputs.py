"""Download the official initial-image/instruction inputs, without private references."""
import zipfile
import gdown
from tools.prepare_mobileclip_navigation import ROOT

def main():
    destination=ROOT/'.cache/worldnav_test.zip'
    if destination.exists():
        with zipfile.ZipFile(destination) as z:assert z.testzip() is None
        print('Test inputs already available',flush=True);return
    temporary=destination.with_suffix('.download')
    assert gdown.download(id='1BO_-s-jIBJJ1sRlNO3rdGhJ2Uhe5uA7v',output=str(temporary),quiet=False,use_cookies=False,resume=True)
    with zipfile.ZipFile(temporary) as z:assert z.testzip() is None
    temporary.replace(destination);print('Official test inputs ready',destination,flush=True)

if __name__=='__main__':main()

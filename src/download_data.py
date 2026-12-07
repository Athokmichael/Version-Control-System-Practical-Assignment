"""Download the CC BY 4.0 DataCo dataset and validate publisher-equivalent bytes."""
import argparse
import hashlib
import tempfile
from pathlib import Path
from urllib.request import urlopen

PUBLISHER_URL='https://data.mendeley.com/public-files/datasets/8gx2fvg2k6/files/72784be5-36d3-44fe-b75d-0edbf1999f65/file_downloaded'
MIRROR_URL='https://raw.githubusercontent.com/Rabe3aa/DataCo-Supply-Chain/master/DataCoSupplyChainDataset.csv'
PUBLISHER_SHA256='fa6d022ed437155e1a2f0378710602848703c8a7f203f7ff5d77805bf8480aa6'
LF_SHA256='994b3c8d24049cc46bf20e8161fedece9a9b95376cc0dc929921d76cf6b9bc0d'


def verify(data):
    actual=hashlib.sha256(data).hexdigest()
    if actual==PUBLISHER_SHA256:
        return actual
    # Mirror differs only in line endings. Validate against publisher bytes too.
    restored=data.replace(b'\r\n',b'\n').replace(b'\n',b'\r\n')
    if actual==LF_SHA256 and hashlib.sha256(restored).hexdigest()==PUBLISHER_SHA256:
        return actual
    raise ValueError(f'Dataset checksum mismatch: {actual}')


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--mirror',action='store_true',help='Use public GitHub mirror, validating publisher-equivalent contents')
    parser.add_argument('--output',type=Path,default=Path(__file__).resolve().parents[1]/'data/DataCoSupplyChainDataset.csv')
    args=parser.parse_args()
    if args.output.exists():
        print('Verified existing dataset:',verify(args.output.read_bytes()))
        return
    url=MIRROR_URL if args.mirror else PUBLISHER_URL
    print('Downloading',url,flush=True)
    try:
        with urlopen(url,timeout=120) as response:
            data=response.read()
        checksum=verify(data)
    except Exception as error:
        parser.exit(1,f'Download failed: {error}. See README.md for manual download or --mirror.\n')
    args.output.parent.mkdir(parents=True,exist_ok=True)
    # Publish only a verified complete download.
    with tempfile.NamedTemporaryFile(dir=args.output.parent,delete=False) as temporary:
        temporary.write(data)
        temp_path=Path(temporary.name)
    temp_path.replace(args.output)
    print('Saved',args.output,'SHA-256:',checksum)

if __name__=='__main__':
    main()

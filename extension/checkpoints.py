"""Public resources. HTTPS only. Explicit fetch via CLI. Never loads a whole pickled module."""
import hashlib
from pathlib import Path
from urllib.request import urlopen

git='https://raw.githubusercontent.com/lucas-maes/le-wm/8edfeb336732b5f3ce7b8b210d0ba370a09e2cac/'
hf='https://huggingface.co/'
ngc=hf+'Zunzhi/ngc-checkpoints/resolve/c62f91b9d6012766191776ba589591b4cb357854/checkpoints/training/checkpoints/'
FILES={
  'module.py':(git+'module.py','0B258A9E8DC24C29FCB1E8C50A09EC78B8EA85AEB79E21DD8ADF712396646620'),
  'jepa.py':(git+'jepa.py','41BAD7FD21E0F14AEA4C9C3D39A9C87037E787746D953AB62CDC0677E938CE96'),
  'push.pt':(hf+'quentinll/lewm-pusht/resolve/22b330c28c27ead4bfd1888615af1340e3fe9052/weights.pt','48938400AE3464C9680731287F583A9CB516F55A8EC64EA13A91BE47FB15B607'),
  'rooms.pt':(hf+'quentinll/lewm-tworooms/resolve/77adaae0bc31deab21c93740d1f8bb947cd0bdec/weights.pt','566F223624EA4BFB39DBFE6AE731198DD6EA73B7B8919FED6B1ECAFCA810F7DD'),
  'rooms2.pt':(ngc+'tworoom-seed3073/weights_epoch_10.pt','1AB2C020A74C979EAE6E82EF52CEF08ECD081147319FF43B21224A9E6362B8C1'),
  'push2.pt':(ngc+'pusht-seed3073/weights_epoch_10.pt','613876B961EEC709108E56BFF122258549F0398B7139FA4AF717CFB5120709B0')}

def checked(path):
    url, sha=FILES[path.name]
    data=path.read_bytes()
    if hashlib.sha256(data).hexdigest().upper()!=sha: raise ValueError('Hash mismatch '+path.name)
    return data

if __name__=='__main__':
    import sys
    base=Path(sys.argv[1])
    base.mkdir(parents=True,exist_ok=True)
    for name,(url,sha) in FILES.items():
        dest=base/name
        if not dest.exists():
            print('Fetching',name,flush=True)
            with urlopen(url,timeout=120) as r: data=r.read()
            if hashlib.sha256(data).hexdigest().upper()!=sha: raise ValueError(name)
            dest.write_bytes(data)
        checked(dest)
        print('Verified',name)

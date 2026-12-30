"""Make numeric policy inputs from the v0.8 manifest files and pinned archive."""
import sys, json, hashlib
from pathlib import Path
import numpy as np
import blosc, h5py, zstandard
here=Path(__file__).resolve().parent
sys.path.insert(0,str(here.parent))
import room_blind as rb
from upstream.rooms.trials import NumericOnly

def digest(path):
    with path.open('rb') as f:return hashlib.file_digest(f,'sha256').hexdigest()
def main(raw,data):
    base=raw/'manifests/v0.8/tworoom'
    files=sorted(base.glob('*.json'))
    assert len(files)==6
    inputs={f.name:digest(f) for f in files}
    batches=[json.loads(f.read_text()) for f in files]
    pairs=[p for b in batches for p in b['pairs']]
    assert len(pairs)==600 and all(p['cross_room'] and p['source_window_clean'] for p in pairs)
    rows=np.array([p['start_row'] for p in pairs])
    assert np.array_equal(rows+25,[p['goal_row'] for p in pairs])
    assert digest(data/'meta.bin')=='427f31dc46ed9407285fb84bb66970c44c350f2bfec738260314c9dce7c5f85e'
    assert digest(data/'tworoom.tar.zst')=='494b1a02f0765cd9a0d9daf1786c419ced1009977fc45d01e3158932f8d080ca'
    with h5py.File(NumericOnly(data/'meta.bin'),'r') as h:
        ep=h['ep_idx'][:][rows]
        assert np.array_equal(ep,[p['episode_id'] for p in pairs])
        states=h['proprio'][:]
        s=states[rows]
        g=states[rows+25]
        a=h['action'][:][rows[:,None]+np.arange(25)]
        np.testing.assert_allclose(np.linalg.norm(g-s,axis=1),[p['euclidean_distance'] for p in pairs],atol=.0001)
        chunks=[]
        for chunk in np.unique((rows+25)//100):
            c=h['pixels'].id.get_chunk_info_by_coord((int(chunk)*100,0,0,0))
            chunks.append((c.byte_offset+512,c.size,np.flatnonzero((rows+25)//100==chunk)))
    xy=np.zeros((len(rows),2),'i2')
    with (data/'tworoom.tar.zst').open('rb') as f,zstandard.ZstdDecompressor().stream_reader(f) as rd:
        for offset,size,idx in sorted(chunks):
            rd.seek(offset)
            block=np.frombuffer(blosc.decompress(rd.read(size)),'u1').reshape(100,224,224,3)
            for k in idx:xy[k]=rb.locate(block[(rows[k]+25)%100])
    names=np.repeat([f.stem for f in files],100)
    print(inputs, len(np.unique(rows)),len(np.unique(ep)))
    (here/'sources.json').write_text(json.dumps(inputs,indent=2)+'\n')
    np.savez_compressed(here/'inputs.npz',names=names,rows=rows,ep=ep,start=s,goal=g,xy=xy,demo=a)
if __name__=='__main__':main(*map(Path,sys.argv[1:]))

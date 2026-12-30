"""Uses externally downloaded CLEAR v0.8 Python code and the sparse public archive."""
from pathlib import Path
import sys
import numpy as np
import h5py,blosc,zstandard
here=Path(__file__).resolve().parent
sys.path.insert(0,str(here.parent))
import room_blind as rb
from upstream.rooms.trials import NumericOnly
from extract import digest

def main(raw,data):
    sys.path.insert(0,str(raw))
    from clear_lewm.tasks import tworoom_invalid_transition_prefix as invalid
    from clear_lewm.topology import canonical_tworoom_geometry, point_is_clear
    assert digest(data/'meta.bin')=='427f31dc46ed9407285fb84bb66970c44c350f2bfec738260314c9dce7c5f85e'
    assert digest(data/'tworoom.tar.zst')=='494b1a02f0765cd9a0d9daf1786c419ced1009977fc45d01e3158932f8d080ca'
    geo=canonical_tworoom_geometry()
    with h5py.File(NumericOnly(data/'meta.bin'),'r') as h:
        p=h['proprio'][:]
        e=h['ep_idx'][:]
        z=invalid(h)
        rows=np.flatnonzero((e[25:]==e[:-25]) & (z[25:]==z[:-25]) &
                            ((p[25:,0]-112)*(p[:-25,0]-112)<0))
        rows=np.array([i for i in rows if point_is_clear(geo,p[i]) and point_is_clear(geo,p[i+25])])
        rows=rows[np.linalg.norm(p[rows]-p[rows+25],axis=1)>=8]
        ep=e[rows]
        s=p[rows]
        g=p[rows+25]
        moderate=np.linalg.norm(g-s,axis=1)>=16
        print(len(rows),len(np.unique(ep)),moderate.sum(),len(np.unique(ep[moderate])),flush=True)
        assert (len(rows),len(np.unique(ep)),moderate.sum(),len(np.unique(ep[moderate])))==(8325,1421,8294,1415)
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
    np.savez_compressed(here/'census.npz',rows=rows,ep=ep,start=s,goal=g,xy=xy,moderate=moderate)
if __name__=='__main__':main(*map(Path,sys.argv[1:]))

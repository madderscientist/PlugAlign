import struct
from pathlib import Path
ROOT=Path(__file__).resolve().parents[1]/'assets/hands'
def read(p):
    vs=[];fs=[]
    if p.suffix=='.obj':
        for line in p.read_text().splitlines():
            if line.startswith('v '):vs.append(tuple(map(float,line.split()[1:4])))
            if line.startswith('f '):fs.append([int(i.split('/')[0])-1 for i in line.split()[1:]])
    else:
        ids={}
        for t in struct.iter_unpack('<12fH',p.read_bytes()[84:]):
            fs.append([ids.setdefault(t[i:i+3],len(ids)) for i in (3,6,9)])
        vs=list(ids)
    return vs,fs
if __name__=='__main__':
 for p in ROOT.rglob('*'):
    if p.suffix not in ('.obj','.stl'):continue
    vs,fs=read(p)
    print(p.name, len(fs), [(round(min(a),5),round(max(a),5)) for a in zip(*vs)])

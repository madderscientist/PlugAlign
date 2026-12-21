"""Verify rendered shards (3D projections, visibility, nearest empty socket) and optionally export legacy dx/dy qwen.jsonl.

Note: Canonical Scheme B1 training (`plug`, `socket`, `yaw_deg`) uses `train/prepare_qwen_dataset.py`.
Use `--verify-only` for a strictly read-only integrity check that writes no files.
"""
import argparse,json,math,struct,sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]/'src'))
from direction import clear_cn_pair, project, verify_mixed_row
from recipes import HISTORICAL_SITES

PROMPT='<image>估计从插头接触基准到匹配孔基准的误差。只输出JSON对象，dx为水平像素位移按整图宽归一化到1000后的整数，dy为垂直像素位移按整图高归一化到1000后的整数，右、下为正；yaw_deg为从板外正视的转角（整数度），逆时针为正，取最近等价方向。'

def verify_metadata(row):
    # Frozen evaluations of the original families predate symmetry metadata.
    if row.get('experiment') == 'mixed' and (
            'symmetry_order' in row or row.get('plug') not in HISTORICAL_SITES):
        verify_mixed_row(row)

def verify_row(root,r):
    verify_metadata(r)
    img=root/r['image']
    with img.open('rb') as f:
        if struct.unpack('>II',f.read(24)[16:24])!=tuple(r['resolution']):
            raise ValueError(f'Resolution mismatch: {img}')
    if math.dist(project(r,0,0),r['tip_px'])>=.005:
        raise ValueError(f'Tip projection mismatch: {img}')
    if math.dist(project(r,*r['xy_mm']),r['target_px'])>=.005:
        raise ValueError(f'Target projection mismatch: {img}')
    if r.get('symmetry_order')==0 and r['yaw_deg']!=0:
        raise ValueError(f'Unobservable yaw for an unkeyed connector: {img}')
    if 'occupied_neighbors' in r or 'total_neighbors' in r:
        used,total=r['occupied_neighbors'],r['total_neighbors']
        if (type(used) is not int or type(total) is not int or not 0<=used<=total
                or (used and not .2<=used/total<=.8)):
            raise ValueError(f'Invalid occupancy: {img}')
        if r['carrier']=='cn_strip' and not clear_cn_pair(
                r['xy_mm'],r['yaw_deg'],r['other_socket_centers_mm'],lambda pt:project(r,*pt)):
            raise ValueError(f'Ambiguous pair of CN slots: {img}')
        free=len(r['other_socket_centers_mm'])
        homogeneous=(r['carrier'] in ('switch','optical_switch','cn_strip','strip') or
                     (r['carrier']=='usb_hub' and r['socket'] in ('USB-A','USB-C')) or
                     (r['carrier']=='rack' and r['socket']=='XLR'))
        if free+used>total or (homogeneous and free+used!=total):
            raise ValueError(f'Inconsistent number of free sockets: {img}')
    for pos in r.get('other_socket_centers_mm',[]):
        if math.hypot(*pos)<=math.hypot(*r['xy_mm'])+.999:
            raise ValueError(f'Closer compatible socket in the mating plane: {img}')
        try:other=project(r,*pos)
        except ValueError:continue  # Far end of a long strip behind the camera.
        if math.dist(other,r['tip_px'])<=math.dist(r['target_px'],r['tip_px'])+2.99:
            raise ValueError(f'Closer compatible socket in the image: {img}')
    if 'grasp_height_mm' in r:
        gx,gy=project(r,0,0,1)
        tx,ty=project(r,0,0)
        if abs(math.degrees(math.atan2(tx-gx,ty-gy)))>30.05:
            raise ValueError(f'Grasp tilt exceeds 30 deg: {img}')
    min_visible=.10 if r.get('experiment') in ('A2','mixed') else .22
    if abs(r['yaw_deg'])>45 or r['visible_rim']<min_visible:
        raise ValueError(f'Yaw/visibility out of range: {img}')

def export(root,rows=None,suffix='',verify=False,write=True):
    root=Path(root)
    if rows is None:
        rows=[json.loads(s) for s in (root/f'truth{suffix}.jsonl').read_text().splitlines() if s.strip()]
    if not rows:raise ValueError(f'No rows found in {root}')
    samples=[]
    for r in rows:
        if verify:verify_row(root,r)
        else:verify_metadata(r)
        if not write:
            continue
        yaw=r['yaw_deg']
        if r['family']=='Hex':yaw=(yaw+30)%60-30
        dx,dy=(round(v/n*1000) for v,n in zip(r['delta_px'],r['resolution']))
        action=dict(dx=dx,dy=dy,yaw_deg=round(yaw))
        samples.append(dict(image=r['image'],conversations=[
            {'from':'human','value':PROMPT},
            {'from':'gpt','value':json.dumps(action,separators=(',',':'))}]))
    if write:
        (root/f'qwen{suffix}.jsonl').write_text(
            ''.join(json.dumps(s,ensure_ascii=False)+'\n' for s in samples),encoding='utf8')
    return len(rows)

def main():
    p=argparse.ArgumentParser(description='Verify shard geometry/projections and optionally export legacy dx/dy qwen.jsonl.')
    p.add_argument('root',nargs='?',default='output/runs/batch01')
    p.add_argument('suffix',nargs='?',default='')
    p.add_argument('--verify',action='store_true',help='Re-verify PNG dimensions and 3D projections, then export legacy qwen.jsonl')
    p.add_argument('--verify-only',action='store_true',help='Read-only verification of PNG dimensions, 3D projections, and nearest empty socket (writes nothing)')
    a=p.parse_args()
    if a.verify_only:
        n=export(a.root,suffix=a.suffix,verify=True,write=False)
        print('Verified',n,'samples (read-only)')
    else:
        n=export(a.root,suffix=a.suffix,verify=a.verify,write=True)
        print('Exported',n,'samples' + (' (verified)' if a.verify else ''))

if __name__=='__main__':
    main()

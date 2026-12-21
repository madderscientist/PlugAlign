"""Experiment A2: quotas in input-pixel units; fixed camera, plug and carrier."""
from functools import lru_cache
import hashlib, math, os, random

PIXELS=(0,5,10,20,40,80,120)
ANGLES=(0,2,5,10,20,45)
PX_PCT=(15,15,20,20,20,10)
YAW_PCT=(20,15,15,20,30)

@lru_cache(None)
def schedule(split,block):
    # Independent permutations in each 300 samples give exact marginals.
    salt=os.getenv('INSERT_JOB_SEED','A2')
    rng=random.Random(f'{salt}:{split}:{block}')
    def mix(pct):
        values=[i for i,p in enumerate(pct) for _ in range(3*p)]
        rng.shuffle(values)
        return values
    return list(zip(mix(PX_PCT),mix(YAW_PCT)))

def bins(split,i):
    return schedule(split,i//300)[i%300]

def cell_for(x,y,yaw,du,dv):
    if math.hypot(du,dv)<10:
        # A has no poses in this region. Finer cells avoid putting all nearly
        # aligned cases into the same few 1-mm bins.
        return f'near:{math.floor(du*2)}:{math.floor(dv*2)}:{math.floor(yaw)}'
    return f'{math.floor(x)}:{math.floor(y)}:{math.floor(yaw/5)}'

def split_for(cell):
    return 'test' if int.from_bytes(hashlib.sha256(cell.encode()).digest()[:4],'big')%11==0 else 'train'

def candidates(row,split,i):
    j,k=bins(split,i)
    seed=24000000+i+(1000000 if split=='test' else 0)
    rng=random.Random(seed)
    m=row['camera_world_mm']
    w,h=row['resolution']
    sx,sy=row['shift']
    f=w*row['focal_mm']/row['sensor_mm']
    for _ in range(12000):
        radius=rng.uniform(PIXELS[j]+.002,PIXELS[j+1]-.002)
        phi=rng.uniform(-math.pi,math.pi)
        du,dv=radius*math.cos(phi),radius*math.sin(phi)
        yaw=rng.choice([-1,1])*rng.uniform(ANGLES[k]+.001,ANGLES[k+1]-.001)
        u,v=row['tip_px']
        rx=(u+du-w/2+w*sx)/f
        ry=(h/2+w*sy-v-dv)/f
        a,b,c=[r[0]*rx+r[1]*ry-r[2] for r in m[:3]]
        if c>=0:continue
        x=m[0][3]-m[2][3]*a/c
        y=m[1][3]-m[2][3]*b/c
        cell=cell_for(x,y,yaw,du,dv)
        if split_for(cell)!=split:continue
        yield x,y,yaw,cell,seed

def pose(row,split,i,tip_vertices,receptacle,fixed,place,occupancy=None):
    import generate as g
    import carriers
    from mathutils import Matrix,Vector
    from math import radians
    j,k=bins(split,i)
    # Sample the actual metal face between the 12.42 x 4.92 cutout and 14 x 6.5 lip.
    lip=[Vector((x,sign*2.82,.005)) for sign in (-1,1) for x in (-5,-3,-1,1,3,5)]
    lip.extend(Vector((sign*6.58,y,.005)) for sign in (-1,1) for y in (-1.5,-.5,.5,1.5))
    def supported(p):
        ok,pt,n,_,obj,_=g.sc.ray_cast(g.graph,Vector((p.x,p.y,-.018)),Vector((0,0,1)),distance=.024)
        return ok and obj in receptacle and abs(pt.z)<.003 and n.z>.9
    nearby=occupancy.free() if occupancy else carriers.other_ports(
        row['socket'],row['carrier'],row['socket_size_mm'][0])
    def blocked(point):
        ray=Vector(point)-g.cam.location
        hit,_,_,_,obj,_=g.sc.ray_cast(g.graph,g.cam.location,ray.normalized(),distance=ray.length)
        return hit and 'port_xy_mm' in obj
    for x,y,yaw,cell,seed in candidates(row,split,i):
        M=Matrix.Translation((x,y,0)) @ Matrix.Rotation(radians(yaw),4,'Z')
        if occupancy and not occupancy.fit(M):continue
        place(fixed,M)
        if occupancy and occupancy.selected and (blocked((x,y,0)) or blocked((0,0,0))):continue
        q=g.uv((x,y,0))
        if not (68<q[0]<572 and 68<q[1]<412):continue
        others=[M@Vector((u,v,0)) for u,v in nearby]
        if any(v.length<=math.hypot(x,y)+.001 or
               math.dist(row['tip_px'],g.uv(v))<=math.dist(row['tip_px'],q)+.01 for v in others):
            continue
        if not any(supported(p) for p in tip_vertices):continue
        # The plug, jaws and camera are rigidly fixed. The target stays below z=0.
        visible=[g.uv(M@p) for p in lip if g.visible(M@p)]
        if len(visible)<2 or max(math.dist(visible[0],v) for v in visible)<6:continue
        delta=[u-v for u,v in zip(q,row['tip_px'])]
        dist=math.hypot(*delta)
        if not PIXELS[j]<=dist<PIXELS[j+1]:continue
        if cell_for(x,y,yaw,*delta)!=cell:continue
        return dict(row,image=f'images/{i:06}.png',xy_mm=[x,y],yaw_deg=yaw,
                    target_px=q,delta_px=delta,delta_1000=[delta[0]/.64,delta[1]/.48],
                    other_socket_centers_mm=[[v.x,v.y] for v in others],
                    seed=seed,pose_cell=cell,visible_rim=len(visible)/len(lip),
                    experiment='A2',pixel_bin=j,angle_bin=k,contact_verified=True)
    raise RuntimeError(f'No supported visible A2 pose: {split} {i} bins {j},{k}')

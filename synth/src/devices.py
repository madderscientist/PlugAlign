"""Blender 5.3: matched equipment, connector and wrist image generator."""
import bpy,sys,random,json,argparse,math,time,os
from functools import lru_cache
from mathutils import Matrix,Vector
from pathlib import Path
sys.path.insert(0,str(Path(__file__).resolve().parent))
import generate as g, models as m, carriers,rich,mount,recipes,fingers
import grip as grip_geometry
import direction
import neighbors
from connector_catalog import SPECS
from math import pi,cos,sin
P=argparse.ArgumentParser()
P.add_argument('--out',default='output/runs/batch01')
P.add_argument('--min-side-deg',type=float,default=0,help='Minimum absolute wrist azimuth for oblique review sets')
P.add_argument('--view',choices=('mixed','standard','narrow'),default='mixed')
P.add_argument('--narrow-rate',type=float,default=.35,help='Narrow view probability in mixed mode')
P.add_argument('--wide-reference',action='store_true',help='Render a 32 mm reference for each narrow image')
P.add_argument('--samples',type=int,default=12)
P.add_argument('--seed',type=int,default=489)
P.add_argument('--count',type=int,default=18)
P.add_argument('--start',type=int,default=0)
P.add_argument('--split',choices=('train','test'))
P.add_argument('--experiment-a',action='store_true',help='Fixed USB-A fixture; only the relative planar pose changes')
P.add_argument('--a2',action='store_true')
P.add_argument('--mixed',action='store_true',help='Full equipment dataset with pose quotas')
P.add_argument('--views-per-scene',type=int,default=5)
P.add_argument('--fixed-scene',action='store_true',help='Keep plug, carrier, gripper, and lighting fixed; vary only camera and relative pose')
P.add_argument('--scene-seed',type=int,default=489,help='Fixed lighting/material seed used with --fixed-scene')
P.add_argument('--dense',action='store_true',help='Require 50–80% occupancy for multi-port reviews')
P.add_argument('--optix',action='store_true')
P.add_argument('--poses-only',action='store_true')
P.add_argument('--worker-stdin',action='store_true',help='Persistent worker: read JSON task lines from stdin')
P.add_argument('--qa',type=Path)
P.add_argument('--save',action='store_true')
for key in recipes.FIELDS:
    P.add_argument('--'+key.replace('_','-'))
P.add_argument('--catalog',action='store_true',help='Render one example for each reference scene')
P.add_argument('--grasp-pair',action='store_true',help='Compare X and Y closure with one camera-to-gripper mount')
P.add_argument('--sweep',action='store_true',help='Compare all fingers with one recipe and seed')
a=P.parse_args(sys.argv[sys.argv.index('--')+1:])
if a.a2:a.experiment_a=True
if a.views_per_scene<1:P.error('--views-per-scene must be >= 1')
if a.worker_stdin:
    a.mixed=True
if a.mixed:
    if (not a.worker_stdin and not a.split) or a.experiment_a or a.sweep or a.catalog or a.grasp_pair:
        P.error('Mixed requires plain train/test')
    from pose_a2 import bins,PIXELS,ANGLES
if (a.optix or a.poses_only) and not (a.a2 or a.mixed):P.error('Requires --a2 or --mixed')
if not 0<=a.min_side_deg<=65:P.error('--min-side-deg must be in [0,65]')
if not 0<=a.narrow_rate<=1:P.error('--narrow-rate must be between 0 and 1')
root=Path(a.out).resolve()
if not a.worker_stdin:
    for subdir in ('images','metadata'):
        (root/subdir).mkdir(parents=True,exist_ok=True)
    if a.save:(root/'scenes').mkdir(exist_ok=True)
    if a.qa:(root/'qa').mkdir(exist_ok=True)
sources=m.sources
end=m.end
sites={'switch':'ee74341762 b964a53a2f','pc':'d0e5f86676 0ef1e97717','rack':'5a4398f864 cb6dfaf483','wall':'624b401bc6 02979105fc',
'extension':'fd0be1f6a9 c04fc6dedf','strip':'07a1597fdc','coupler':'50de724e6f 24c209abd9'}
sites.update(optical_switch='user_real_qsfp40g_dense_switch.jpg',cn_strip='user_real_cn_3slot_powerstrip_rot180.jpg',usb_hub='USB_B',
             door_lock='03_Unbranded_Pin_Tumbler_Euro_cylinder_cropped.jpg',cabinet_lock='07_Desk_Wafer_Tumbler_Lock.jpg',
             pcb='ATX_24pin',audio_panel='TRS_35_635mm',din_panel='Terminal_Block',
             ev_post='EV_Type2_J1772_CCS',dash='OBD2_J1962',handheld='Lightning')
BASE_ITEMS=list(recipes.recipes(**{k:getattr(a,k) for k in recipes.FIELDS}))
if not BASE_ITEMS:P.error('Incompatible or unknown combination; see recipes.py')
HIST_POOL=recipes.historical_partition(BASE_ITEMS)
_POOL_CACHE={}
job_seed=os.getenv('INSERT_JOB_SEED') if a.mixed else None
pool=[]
choices_by_family={}

def set_split_context(split,jseed):
    global job_seed,pool,choices_by_family
    a.split=split
    job_seed=jseed if a.mixed else None
    if job_seed is not None:
        os.environ['INSERT_JOB_SEED']=job_seed
    key=(split,job_seed,a.fixed_scene)
    cached=_POOL_CACHE.get(key)
    if cached is not None:
        pool,choices_by_family=cached
        return
    if a.fixed_scene:
        if any(getattr(a,k) for k in recipes.FIELDS):
            # Filtered fixtures still obey the global recipe holdout. Only
            # the dedicated USB-A experiment has its own pose-based split.
            chosen=BASE_ITEMS
            if split and not (len(BASE_ITEMS)==1 and recipes.recipe_key(BASE_ITEMS[0])==recipes.FIXED_A):
                chosen=recipes.mixed_split(BASE_ITEMS,split)
            if not chosen:P.error('No matching fixed recipe in '+split)
            cur=chosen[:1]
        else:
            fixed_map=dict(zip(recipes.FIELDS,recipes.FIXED_A))
            cur=[next(recipes.recipes(**fixed_map))]
    else:
        cur=list(HIST_POOL) if job_seed or split else recipes.ordered(BASE_ITEMS,a.seed)
        if a.experiment_a:
            if not split or a.catalog or a.sweep or a.grasp_pair:P.error('Experiment A requires a plain train/test split')
            cur=[next(recipes.recipes(plug='USB-A',socket='USB-A',carrier='pc',gripper='robotiq',
                                      plug_style='plain',socket_style='gasket',grasp_axis='x'))]
        elif split:
            cur=recipes.mixed_split(cur,split)
            if job_seed:random.Random(f'{job_seed}:pool:{split}').shuffle(cur)
            elif not a.mixed:cur=recipes.ordered(cur,a.seed)
            if not cur:P.error('Too few recipes for a split')
    by_fam={}
    for r in cur:by_fam.setdefault(r['plug'],[]).append(r)
    # Interleave hosts so short filtered reviews include distinct installations.
    for name,rows in by_fam.items():
        groups={}
        for r in rows:groups.setdefault(r['carrier'],[]).append(r)
        by_fam[name]=[bucket[k] for k in range(max(map(len,groups.values())))
                      for bucket in groups.values() if k<len(bucket)]
    _POOL_CACHE[key]=(cur,by_fam)
    pool,choices_by_family=cur,by_fam

if a.experiment_a:
    fixture=json.loads((Path(__file__).resolve().parents[1]/'output/samples/metadata/row_19.json').read_text())
if not a.worker_stdin:
    set_split_context(a.split,job_seed)
if a.catalog:
    if a.grasp_pair or a.sweep or any(getattr(a,k) for k in recipes.FIELDS):P.error('Catalog has fixed recipes')
    examples='USB-A:pc NEMA5:extension VGA:pc CEE:coupler XLR:rack BS1363:wall USB-C:pc AS3112:extension HDMI:pc T12:wall DE9:pc DIN5:rack NEMA1:strip DP:pc Schuko:extension NEMA5:strip RJ45:switch SFP:switch'.split()
    pool=[]
    for i,item in enumerate(examples):
        plug,site=item.split(':')
        jaw=(*recipes.JAWS,'rby1')[i%9]
        if not recipes.compatible(plug,jaw):jaw='panda'
        pool.append(next(recipes.recipes(plug=plug,socket=plug,carrier=site,gripper=jaw)))
if a.sweep:
    if a.gripper:P.error('--sweep requires unrestricted grippers')
    base=pool[0]
    axis=a.grasp_axis or 'x'
    pool=[dict(base,gripper=j,grasp_axis=axis) for j in recipes.JAWS if recipes.compatible(base['plug'],j,axis,base['plug_style'])]
    if not pool:P.error('No compatible gripper for sweep')
    a.count=len(pool)

if a.grasp_pair:
    if a.sweep or a.grasp_axis:P.error('Use --grasp-pair without --sweep or --grasp-axis')
    base=next((r for r in pool if all(recipes.compatible(r['plug'],r['gripper'],ax,r['plug_style']) for ax in ('x','y'))),None)
    if not base:P.error('No matching two-axis grip for this configuration')
    pool=[dict(base,grasp_axis=ax) for ax in ('x','y')]
    a.count=2

def place(objects,M):
    for ob in objects:ob.matrix_world=M
    bpy.context.view_layer.update()

@lru_cache(maxsize=4096)
def _narrow_block(jseed,split,block):
    return frozenset(random.Random(f'{jseed or "views"}:{split}:{block}').sample(range(300),105))

def is_narrow(i,seed):
    if a.view!='mixed':return a.view=='narrow'
    if a.mixed:return (i%300) in _narrow_block(job_seed,a.split,i//300)
    return a.view=='narrow' or (a.view=='mixed' and random.Random('view:'+str(seed)).random()<a.narrow_rate)

def frame_seed(i,retry):
    if job_seed:return random.Random(f'{job_seed}:{a.split}:{i}:{retry}').getrandbits(52)
    if a.mixed and i>=75:return 10000000+2*(i*68+retry)+int(a.split=='test')
    seed=a.seed if a.sweep or a.grasp_pair else a.seed+i
    if a.split:seed+=100000*retry+(50000 if a.split=='test' else 0)
    return seed

def _dedup_tips(verts):
    seen={}
    for v in verts:
        key=(round(v.x*6.67),round(v.y*6.67))
        if key not in seen:seen[key]=v
    pts=list(seen.values())
    if len(pts)<=4:return pts
    extremes=[min(pts,key=lambda v:v.x),max(pts,key=lambda v:v.x),
              min(pts,key=lambda v:v.y),max(pts,key=lambda v:v.y)]
    ordered=[]
    added=set()
    for v in extremes+pts:
        vid=id(v)
        if vid not in added:
            added.add(vid)
            ordered.append(v)
    return ordered

def _cam_uv(cam_mat,f,sx,sy,pt):
    d=pt-cam_mat.translation
    Z=d.dot(cam_mat.col[2].xyz)
    if Z>=0:return None
    X=d.dot(cam_mat.col[0].xyz)
    Y=d.dot(cam_mat.col[1].xyz)
    return [320.0-640.0*sx-f*X/Z,240.0+640.0*sy+f*Y/Z]

def prepare(i,retry=0):
    if a.fixed_scene:
        recipe=pool[0]
    elif a.mixed:
        # Continue the cycle across shard boundaries, even when there are
        # fewer scenes per shard than families. Respect all recipe filters.
        families=[name for name in recipes.SITES if name in choices_by_family]
        block,index=divmod(i//a.views_per_scene,len(families))
        prefix=f'{job_seed}:' if job_seed else ''
        random.Random(f'{prefix}{a.split}:{block}').shuffle(families)
        family=families[index]
        choices=choices_by_family[family]
        recipe=choices[(block+retry)%len(choices)]
    else:
        recipe=pool[(i+retry*317)%len(pool)]
    kind,site,sock=map(recipe.get,('plug','carrier','socket'))
    order=recipes.SYMMETRY[kind]
    seed=frame_seed(i,retry)
    narrow=is_narrow(i,seed)
    ref,_,grip,z=sources[kind]
    # Grip the front of the long transceiver housing so both fingertips can enter the crop.
    if kind=='SFP':
        if a.fixed_scene or narrow or (a.mixed and any(is_narrow(j,frame_seed(j,0)) for j in range(i,((i//a.views_per_scene)+1)*a.views_per_scene))):
            z=11
    if a.experiment_a:narrow=False
    scene_seed=fixture['seed'] if a.experiment_a else (a.scene_seed if a.fixed_scene else seed)
    R=g.R=random.Random(scene_seed)
    g.args.samples=a.samples
    g.setup(kind)
    surface=g.mat('Room',(.23,.23,.23))
    lighting=rich.look(g.sc,surface,[],R,scene_seed)
    m.init()
    obs=lambda:[o for o in g.group.objects if o.type in ('MESH','CURVE')]
    if kind=='QSFP28':g.group['lc_attached']=random.Random(f'lc:{scene_seed}').random()<.6
    W,H=grip_geometry.build_body(kind,recipe['plug_style'],z)
    width=max(W,H)
    before=set(obs())
    across=recipe['grasp_axis']=='y'
    gap=grip_geometry.opening(kind,recipe['plug_style'],recipe['grasp_axis'],grip,before)
    finger_rng=random.Random(f'finger:{scene_seed}')
    mesh_files=fingers.build(recipe['gripper'],gap/2,z,width,rng=finger_rng)
    gripper_finish=fingers.LAST_FINISH
    jaws=set(obs())-before
    rig=Matrix.Rotation(pi/2 if across else 0,4,'Z')
    for ob in jaws:
        ob['finger_side']=1 if ob.data.vertices[0].co.x>0 else -1
        if across:ob.data.transform(rig)
    gap=fingers.seat(jaws,before,recipe['grasp_axis'],gap,z)
    if a.grasp_pair:
        # Test the alternate jaw arrangement on each candidate camera before accepting either image.
        other_gap=grip_geometry.opening(kind,recipe['plug_style'],'x',grip,before) if across else recipes.thickness(kind,recipe['plug_style'])
        turn=Matrix.Rotation(-pi/2 if across else pi/2,4,'Z')
        alternate={}
        for ob in jaws:
            sign=ob['finger_side']
            shift=sign*(other_gap-gap)/2
            alternate[ob]=Matrix.Translation((shift,0,0) if across else (0,shift,0)) @ turn
    carriers.plug_lead(kind,end[kind],z,width,grip)
    plug=obs()
    if sock=='GB2099_CN':m.cn_mains(sock,False,site)
    else:sources[sock][1](sock,False)
    receptacle=set(o for o in obs() if o not in plug)
    base_z=min(v.co.z for ob in receptacle if ob.type=='MESH' for v in ob.data.vertices)
    carriers.build(sock,site,W,H,surface,recipe['socket_style'],base_z=base_z)
    if site in ('optical_switch','switch'):
        detail=[o for o in obs() if o not in plug and o not in receptacle]
        neighbors.bake([('Port bank',detail)])
    occupancy=neighbors.Occupancy(sock,site,W,scene_seed,plug,
                                  alternate if a.grasp_pair else None,dense=a.dense)

    fixed=[o for o in obs() if o not in plug]
    bpy.context.view_layer.update()
    directional = kind in direction.DIRECTIONAL
    wrist_side = direction.GRASP_SIDE.get(kind)
    keyed_pair = a.grasp_pair and directional
    fiber_pad = kind in ('SC-Fiber', 'E2000') and (across or a.grasp_pair)
    if directional:
        finger_tips = [rig @ Vector((sign*gap/2, 0, z)) for sign in (-1, 1)]
        plug_probes = direction.probes(before)
        socket_probes = direction.probes(receptacle)
        if (across and wrist_side) or not socket_probes or (kind in direction.PLUG_FEATURES and not plug_probes):
            raise ValueError(f'Incomplete indexing geometry or wrong grasp axis: {kind}')
    # Probe actual contact and reject holes with no supporting surface.
    graph=g.graph
    tips=[]
    for ob in plug:
        if ob.type!='MESH': continue
        mesh=ob.evaluated_get(graph).data
        tips.extend([v.co.copy() for v in mesh.vertices if abs(v.co.z)<.0001])
    if not tips: raise ValueError(kind+' has no leading rim')
    tips=_dedup_tips(tips)
    # Local BVHs cheaply reject missed contacts before updating the full bank.
    from mathutils.bvhtree import BVHTree
    supports=[BVHTree.FromObject(ob,graph) for ob in receptacle
              if max(v[2] for v in ob.bound_box)>=-.003]
    def can_touch(M):
        inv=M.inverted()
        for tip in tips:
            p=inv@tip
            p.z=-.018
            for tree in supports:
                hit,normal,_,_=tree.ray_cast(p,(0,0,1),.024)
                if hit and abs(hit.z)<.003 and normal.z>.9:
                    return True
        return False
    if a.mixed:
        rim=[v.co.copy() for ob in obs() if ob in receptacle and ob.type=='MESH'
             for v in ob.evaluated_get(graph).data.vertices if abs(v.co.z)<.0001
             and (sock!='PinKey' or (abs(v.co.x)<1.5 and abs(v.co.y)<4.5))
             and (sock!='GB2099_CN' or (abs(v.co.x)<8 and abs(v.co.y)<4.5))]
        if len(rim)<2:raise ValueError('No socket rim: '+kind)
        rim=R.sample(rim,min(len(rim),48))
    # mount() rotates the entire assembly, including lights. Restore the original
    # matrices before sampling another camera in contact-plane coordinates.
    first=i
    base=[(ob,ob.matrix_world.copy()) for ob in g.sc.objects] if a.mixed or a.fixed_scene else []
    rng=R
    def shoot(i,retry):
        seed=frame_seed(i,retry)
        narrow=is_narrow(i,seed) and not a.experiment_a
        R=rng
        if a.mixed:
            R=random.Random(f'camera:{seed}')
            pb,ab=bins(a.split,i)
        if base and (a.fixed_scene or i!=first or retry>0):
            for ob,mat in base:ob.matrix_world=mat
            bpy.context.view_layer.update()
        # An upward ray from just below the face tests for a top face at z=0.
        if a.experiment_a:
            R=random.Random(seed)
            # Hold out entire 1 mm x 1 mm x 5 degree pose cells, not random frames.
            def held_out(x,y,angle):
                import hashlib
                cell=f'{math.floor(x)}:{math.floor(y)}:{math.floor(angle/5)}'
                return int.from_bytes(hashlib.sha256(cell.encode()).digest()[:4],'big')%11==0
        origin_pt=Vector((0,0,0))
        axis_pt=Vector((0,0,min(z,1.0)))
        for trial in range(3000 if a.experiment_a else 40 if a.mixed else 80):
            if not a.mixed:
                yaw=R.uniform(-42,42)
                dx=R.choice([-1,1])*width*R.uniform(.25,.51)
                dy=width*R.uniform(-.38,-.14)
                if site=='cn_strip':
                    dx=R.uniform(-4.5,4.5)
                    dy=R.uniform(-4.5,4.5)
                if kind=='BS1363':dy=width*R.uniform(.06,.23)
                if keyed_pair:dy=abs(dy)
                if a.split:
                    radius=width*R.choice((R.uniform(.025,.19),R.uniform(.19,.58),R.uniform(.30,.78)))
                    phi=R.uniform(-pi,pi)
                    dx,dy=radius*cos(phi),radius*sin(phi)
                    if R.random()<.25:yaw=R.uniform(-8,8)
                if a.experiment_a:
                    yaw=R.uniform(-45,45)
                    if held_out(dx,dy,yaw)!=(a.split=='test'):continue
                if order==0:yaw=0.
                M=Matrix.Translation((dx,dy,0)) @ Matrix.Rotation(math.radians(yaw),4,'Z')
                if not occupancy.fit(M):continue
                place(fixed,M)
            def supported(p):
                ok,point,n,idx,obj,_=g.sc.ray_cast(graph,Vector((p.x,p.y,-.018)),Vector((0,0,1)),distance=.024)
                return ok and obj in receptacle and abs(point.z)<.003 and n.z>.9
            if not a.mixed and not any(supported(p) for p in tips):continue
            margin=36 if narrow else 68
            for k in range(1 if a.experiment_a else (32 if narrow else 14)):
                # In the wrist frame X closes the fingers; the lens looks along the gap.
                # For a buried key both jaws define the X axis, but a random
                # half turn of the wrist would lose the polarity of Y.
                if keyed_pair:
                    # A +X,+Y eye still faces the +Y key after the 90° grip change.
                    mag = R.uniform(a.min_side_deg, 65) if a.min_side_deg > 0 else (
                        R.uniform(0.0, 10.0) if (u_az := R.random()) < 0.45 else
                        (R.uniform(10.0, 35.0) if u_az < 0.82 else R.uniform(35.0, 65.0))
                    )
                    offset, side = -mag, 1
                else:
                    mag = R.uniform(a.min_side_deg, 65) if a.min_side_deg > 0 else (
                        R.uniform(0.0, 10.0) if (u_az := R.random()) < 0.45 else
                        (R.uniform(10.0, 35.0) if u_az < 0.82 else R.uniform(35.0, 65.0))
                    )
                    offset=R.choice((-1,1))*mag
                    side = wrist_side or R.choice((-1,1))
                az=math.radians(offset)+(pi if side>0 else 0)
                if narrow:
                    # Constrain the actual scene footprint as well as the lens FOV.
                    # Sample independently of the target displacement to avoid label leakage.
                    lens=R.uniform(70,114)
                    radius=width*R.uniform(1.22,2.02)*lens/36
                    # The SFP cage overhang hides the PCB edge at steeper elevations.
                    elev=math.radians(R.uniform(39,50) if kind=='SFP' else R.uniform(48,76))
                else:
                    radius=max(width,z*.85)*R.uniform(2.9,4.55)
                    elev=R.uniform(.55,1.05)
                if not narrow and site=='optical_switch' and not across and (not a.mixed or pb<5):
                    radius*=1.47
                if kind=='GB2099_CN':
                    elev=math.radians(R.uniform(32,53) if narrow else R.uniform(30,50))
                elif kind=='PinKey':
                    # Frame the bow pads 29 mm behind the tip while keeping
                    # the small keyway legible, also with the macro lens.
                    elev=math.radians(R.uniform(31,54))
                    radius=R.uniform(38,46)*lens/36 if narrow else R.uniform(51,67)
                    if a.mixed and pb<2:
                        # Foreshorten the real tip-to-slot clearance for
                        # near-aligned frames without hiding the keyway.
                        elev=math.radians(R.uniform(10,19) if pb==0 else R.uniform(18,34))
                        if narrow:radius=R.uniform(46,52)*lens/36
                elif kind.startswith('EV-') and not narrow:
                    # The large mounting flange extends well beyond the grip.
                    # Frame the pads and look under the long charging hood.
                    radius *= .73
                    elev = math.radians(R.uniform(24,45))
                elif kind in SPECS:
                    # A steep macro view sees the backshell instead of the lip.
                    elev=math.radians(R.uniform(28,57) if narrow else R.uniform(26,57))
                    if kind=='QSFP28' and across:
                        elev=math.radians(R.uniform(22,36))
                    if narrow and fiber_pad:
                        # The +Y pad sits above the key or dust shutter.
                        # Look under it while keeping both pad tips in frame.
                        radius = width*R.uniform(1.72, 2.02)*lens/36
                        elev = math.radians(R.uniform(17, 35))
                    if across and kind in ('ATX24','SCART'):
                        # The Y grip is seen along a short end. A crop based
                        # on the full pin-row width loses both finger pads.
                        radius*=R.uniform(.62,.84)
                        elev=math.radians(R.uniform(19,40))
                    if kind in ('GX16','MIL5015'):
                        # Sight line under the leading edge of the lock collar.
                        elev=math.radians(R.uniform(12,20) if kind=='GX16' else R.uniform(18,36))
                        if not narrow:radius*=.78
                elif directional or (a.mixed and not a.fixed_scene):
                    elev=math.radians(R.uniform(26,47) if kind=='SFP' else R.uniform(26,55))
                # At low yaw the SFP board clears the cage by >1 mm. To
                # obtain a real contact inside the 0-5 px bin we need depth
                # foreshortening, even with the longer narrow-view lens.
                if a.mixed and kind=='SFP' and pb<2 and trial>=3:
                    elev=math.radians(R.uniform(6,15) if pb==0 else R.uniform(12,26))
                    if narrow:radius=width*R.uniform(2.07,2.78)*lens/36
                if a.mixed and site=='cn_strip' and pb>=4:
                    # Preserve large pixel offsets with a tighter footprint
                    # rather than moving the blades into the next row.
                    span=(1.32,1.69) if pb==5 else (1.68,2.10)
                    radius=width*R.uniform(*span)*(lens/36 if narrow else 1)
                if a.mixed and kind=='RJ45' and pb==0 and trial>=3:
                    # Foreshorten the latch clearance at low displacement.
                    elev=math.radians(R.uniform(12,23))
                    if narrow:radius=width*R.uniform(1.95,2.65)*lens/36
                if a.mixed and trial>=12 and not a.fixed_scene:
                    if narrow and pb==0 and kind in ('AS3112','BS1363','NEMA5','DIN5','XLR','CEE'):
                        # Wide rims need more than a millimetre of lateral
                        # displacement for a supported contact at small yaw.
                        radius=width*R.uniform(1.72,2.16)*lens/36
                        elev=math.radians(R.uniform(13,24))
                    if across and kind in ('VGA','DE9'):
                        radius*=R.uniform(.68,.9)
                        elev=math.radians(R.uniform(17,32))
                cam=g.cam
                eye=Vector((radius*sin(az)*cos(elev),-radius*cos(az)*cos(elev),radius*sin(elev)))
                if narrow:
                    # For an indexed grip leave space above the mating plane
                    # in a tight crop so the viewer can see the finger ends.
                    aim_z = (.22, .46) if directional else (.05, .32)
                    if fiber_pad:aim_z = (.36, .52)
                    if kind=='PinKey':aim_z = (1.05,1.34)
                    aim=Vector((R.uniform(-.12,.12)*width,R.uniform(-.10,.10)*width,min(width,z)*R.uniform(*aim_z)))
                else:
                    aim=Vector((R.uniform(-.07,.07)*width,0,z*R.uniform(.32,.65)))
                local=Matrix.Translation(eye) @ (aim-eye).to_track_quat('-Z','Y').to_matrix().to_4x4() @ Matrix.Rotation(R.uniform(-.28,.28),4,'Z')
                cam_mat=rig@local
                cam_lens=lens if narrow else R.uniform(27,42)
                sx=R.uniform(-.06,.06)
                sy=R.uniform(-.04,.04)
                sensor_w=cam.data.sensor_width
                if a.experiment_a:
                    local=Matrix(fixture['camera_world_mm'])
                    cam_mat=local
                    cam_lens=fixture['focal_mm']
                    sensor_w=fixture['sensor_mm']
                    sx,sy=fixture['shift']
                    offset=math.degrees(math.atan2(local.translation.x,-local.translation.y))
                # Cheap pure-math screening before touching depsgraph or casting rays.
                f=640.0*cam_lens/sensor_w
                p=_cam_uv(cam_mat,f,sx,sy,origin_pt)
                if p is None or not (margin<p[0]<640-margin and margin<p[1]<480-margin):continue
                if directional and not direction.grip_in_frame(
                        _cam_uv(cam_mat,f,sx,sy,v) for v in finger_tips):continue
                grip_px=_cam_uv(cam_mat,f,sx,sy,axis_pt)
                if grip_px is None or abs(math.atan2(p[0]-grip_px[0],p[1]-grip_px[1]))>math.radians(30):continue
                if a.mixed:
                    # Intersect a pixel-offset ray with the plug contact plane.
                    d=R.uniform(PIXELS[pb]+.002,PIXELS[pb+1]-.002)
                    phi=R.uniform(-pi,pi)
                    if kind=='PinKey' and pb==0:
                        # Only the near side of the tip exposes a clear slot
                        # centre at <5 px. Follow its projected axis and roll.
                        d=R.uniform(3.2,PIXELS[1]-.002)
                        phi=math.atan2(p[1]-grip_px[1],p[0]-grip_px[0])+R.uniform(-.72,.72)
                    yaw=R.choice((-1,1))*R.uniform(ANGLES[ab]+.001,ANGLES[ab+1]-.001) if order else 0.
                    ray=cam_mat.to_3x3()@Vector(((p[0]+d*cos(phi)-320+640*sx)/f,
                        (240+640*sy-p[1]-d*sin(phi))/f,-1))
                    if ray.z>=0:continue
                    loc_c=cam_mat.translation
                    dx,dy,_=loc_c-ray*(loc_c.z/ray.z)
                    if math.hypot(dx,dy)>.85*width:continue
                    q=_cam_uv(cam_mat,f,sx,sy,Vector((dx,dy,0)))
                    if q is None or not (margin<q[0]<640-margin and margin<q[1]<480-margin):continue
                    if not (PIXELS[pb]<=math.hypot(q[0]-p[0],q[1]-p[1])<PIXELS[pb+1]):continue
                    cam.matrix_world=cam_mat
                    cam.data.lens=cam_lens
                    cam.data.sensor_width=sensor_w
                    cam.data.shift_x=sx
                    cam.data.shift_y=sy
                    M=Matrix.Translation((dx,dy,0)) @ Matrix.Rotation(math.radians(yaw),4,'Z')
                    if not can_touch(M) or not occupancy.fit(M):continue
                    place(fixed,M)
                    if not any(supported(v) for v in tips):continue
                else:
                    q=_cam_uv(cam_mat,f,sx,sy,Vector((dx,dy,0)))
                    if q is None or not (margin<q[0]<640-margin and margin<q[1]<480-margin):continue
                    cam.matrix_world=cam_mat
                    cam.data.lens=cam_lens
                    cam.data.sensor_width=sensor_w
                    cam.data.shift_x=sx
                    cam.data.shift_y=sy
                    bpy.context.view_layer.update()
                p=g.uv((0,0,0))
                q=g.uv((dx,dy,0))
                # The same port must win in BOTH the physical plane (>=1.0 mm)
                # and the perspective image (>=3.0 px) to avoid Voronoi-boundary ties.
                others=[M@Vector((x,y,0)) for x,y in occupancy.free()]
                if any(v.length<=math.hypot(dx,dy)+1.0 or
                       math.dist(p,g.uv(v))<=math.dist(p,q)+3.0 for v in others):continue
                if site=='cn_strip' and not direction.clear_cn_pair(
                        (dx,dy),yaw,[v.xy for v in others],lambda pt:g.uv((*pt,0))):
                    continue
                def framed(v):
                    x,y=g.uv(v)
                    return margin<x<640-margin and margin<y<480-margin
                if a.mixed and not (PIXELS[pb]<=math.hypot(q[0]-p[0],q[1]-p[1])<PIXELS[pb+1]):continue
                if not framed((0,0,0)) or not framed((dx,dy,0)):continue
                samples=[M@Vector((W*.35*cos(t*pi/8),H*.32*sin(t*pi/8),.01)) for t in range(16)]
                def assess():
                    if not framed((0,0,0)) or not framed((dx,dy,0)):return None
                    if kind=='PinKey':
                        for y in (-4.4,4.4):
                            u,v=g.uv(M@Vector((0,y,0)))
                            if not (8<u<632 and 8<v<472):return None
                    if kind=='GB2099_CN':
                        # Projected centres between the blades and in the middle
                        # slot should be directly readable, even in a tight crop.
                        if not g.visible((0,0,.01)) or not g.visible((dx,dy,.01)):return None
                        if site=='cn_strip':
                            for x in (-6.35,6.35):
                                if not any(g.visible(M@Vector((x+u,v,.01)))
                                           for u in (0,-.85,.85) for v in (0,-2.9,2.9)):
                                    return None
                    elif directional or kind in SPECS or occupancy.selected or (a.mixed and not a.fixed_scene):
                        # First contact often conceals the centre of a closed
                        # shroud. Accept its nose, never fingers or the rear grip.
                        def nose_or_open(x,y,allow_nose=True):
                            ray=Vector((x,y,0))-cam.location
                            hit,pt,_,_,ob,_=g.sc.ray_cast(graph,cam.location,ray.normalized(),
                                                          distance=ray.length-.015)
                            # Schuko's central retaining screw is the visible
                            # landmark between the two holes in the old model.
                            if not hit or (ob in receptacle and ob.name.startswith('Slotted screw')):return True
                            return allow_nose and ob in before and pt.z<width*.35
                        if not nose_or_open(0,0):return None
                        # A 20 px displacement is often enough to see past a
                        # thin blade. Prefer an unobstructed target while
                        # retaining near-contact views inside a deep shroud.
                        sep=math.dist(p,q)
                        prefer_clear=(sep>=40 and trial<22) or (sep>=20 and trial<3)
                        if kind=='PinKey':prefer_clear=True
                        if not nose_or_open(dx,dy,not prefer_clear):return None
                    cues = {}
                    if directional:
                        cues['socket'] = direction.visible_feature(socket_probes, M)
                        if not cues['socket']:return None
                        if kind in direction.PLUG_FEATURES:
                            cues['plug'] = direction.visible_feature(plug_probes,
                                min_height=direction.PLUG_HEIGHT.get(kind, direction.MIN_HEIGHT))
                            if not cues['plug']:return None
                    if a.mixed:
                        visible=[g.uv(v) for v in (M@t for t in rim) if g.visible(v)]
                        visible=[pt for pt in visible if 5<pt[0]<635 and 5<pt[1]<475]
                        vis=len(visible)/len(rim)
                        threshold=.23 if kind in SPECS and kind!='GB2099_CN' else .1
                        if vis<threshold or not any(math.dist(pt,visible[0])>=6 for pt in visible):return None
                    else:
                        vis=sum(g.visible(v) and (not narrow or (5<g.uv(v)[0]<635 and 5<g.uv(v)[1]<475)) for v in samples)/16
                        if vis<.5:return None
                    def clear(v):
                        d=v-cam.location
                        ok,loc,_,_,obj,_=g.sc.ray_cast(graph,cam.location,d.normalized())
                        return ok and obj in before and loc.z<min(1.6,.09*width) and 10<g.uv(v)[0]<630 and 10<g.uv(v)[1]<470
                    if kind=='GB2099_CN' and not all(any(clear(v) for v in tips if v.x*s>0) for s in (-1,1)):return None
                    # Require a visible span of the leading edge, not just one grazing vertex.
                    points=[]
                    for v in tips:
                        if clear(v):
                            pxy=g.uv(v)
                            if any(math.dist(pxy,t)>=6 for t in points):break
                            points.append(pxy)
                    else:return None
                    metrics=g.wrist_visibility(jaws,before,z,.045 if narrow else .012)
                    if not metrics:return None
                    if directional and (min(metrics[0]) < direction.MIN_FINGER or
                                        metrics[2] < direction.MIN_GAP_ROWS):return None
                    return vis,*metrics,cues
                view=assess()
                if not view:continue
                if a.grasp_pair:
                    for ob,mat in alternate.items():ob.matrix_world=mat
                    cam.matrix_world=turn@rig@local
                    bpy.context.view_layer.update()
                    other=assess()
                    cam.matrix_world=rig@local
                    place(jaws,Matrix.Identity(4))
                    if not other:continue
                vis,fraction,tip_fraction,gap_rows,cues=view
                break
            else:continue
            break
        else:raise RuntimeError('No contact/visibility: '+kind)
        occupancy.frozen=True
        delta=[b-c for b,c in zip(q,p)]
        fov=2*math.atan(cam.data.sensor_width/(2*cam.data.lens))
        forward=-cam.matrix_world.col[2].xyz
        row=dict(grasp_height_mm=z,view_mode='narrow' if narrow else 'standard',horizontal_fov_deg=math.degrees(fov),
            axis_tilt_deg=math.degrees(math.acos(-forward.z)),
            tip_depth_span_mm=2*math.tan(fov/2)*(-cam.location.dot(forward)),socket_size_mm=[W,H],
            family=kind,**recipe,grasp_opening_mm=round(gap,4),grasp_angle_deg=90 if across else 0,gripper_meshes=mesh_files,gripper_finish=gripper_finish,gripper_visible_fraction=sum(fraction),finger_fractions=fraction,
            camera_in_gripper_mm=list(map(list,local)),gap_offset_deg=offset,gap_rows=gap_rows,plug_front_fraction=tip_fraction,
            references=[ref.split()[0],sources[sock][0].split()[1],*sites[site].split()],seed=seed,
            tip_px=p,target_px=q,delta_px=delta,delta_1000=[delta[0]/.64,delta[1]/.48],
            xy_mm=[dx,dy],yaw_deg=yaw,symmetry_order=order,visible_rim=vis,
            occupied_neighbors=len(occupancy.selected),total_neighbors=occupancy.total,
            other_socket_centers_mm=[[v.x,v.y] for v in others],
            camera_world_mm=[list(x) for x in cam.matrix_world],
            focal_mm=cam.data.lens,sensor_mm=cam.data.sensor_width,shift=[cam.data.shift_x,cam.data.shift_y],
            resolution=[640,480],image=f'images/{i:06}.png',**lighting)
        if kind=="QSFP28":row["lc_attached"]=bool(g.group["lc_attached"])
        if kind=='PinKey':
            key_ref='01_Key_anatomy.jpg' if recipe['plug_style']=='plain' else '07_Desk_Wafer_Tumbler_Lock.jpg'
            row['references']=[key_ref,sites[site]]
        if a.split:row['mount_roll_deg']=0
        if directional:
            row['direction'] = cues
            direction.verify_direction(row)
        if a.mixed:row.update(scene_seed=scene_seed,scene_start=first,experiment='mixed',pixel_bin=pb,angle_bin=ab if order else 0,contact_verified=True)
        if job_seed:row['job_seed']=job_seed
        if a.experiment_a:row.update(scene_seed=scene_seed,pose_cell=[math.floor(dx),math.floor(dy),math.floor(yaw/5)])
        return row,plug,receptacle,fixed,jaws

    shoot.occupancy=occupancy
    return shoot


if a.qa:
    sys.path.insert(0,str(a.qa))
    import qa_check,review_shots,assembly_qa

_GPU_BACKEND=None
def configure_gpu():
    global _GPU_BACKEND
    if _GPU_BACKEND is not None:return _GPU_BACKEND
    prefs=bpy.context.preferences.addons['cycles'].preferences
    for backend in ('OPTIX','CUDA'):
        prefs.compute_device_type=backend
        prefs.get_devices()
        for device in prefs.devices:device.use=device.type==backend
        used=[d.name for d in prefs.devices if d.use]
        if used:
            _GPU_BACKEND=backend
            print('CYCLES',backend,used,flush=True)
            return backend
    raise RuntimeError('No OptiX or CUDA GPU device available')

def apply_render_prefs():
    g.sc.render.use_persistent_data=True
    if a.optix and not a.poses_only:
        configure_gpu()
        g.sc.cycles.device='GPU'
        if g.sc.cycles.denoiser!='OPENIMAGEDENOISE':
            g.sc.cycles.denoiser='OPENIMAGEDENOISE'
        g.sc.cycles.denoising_use_gpu=True

_FIXED_SHOOT=None

def check_mixed_resume(root, start, count):
    # Local runs merge every row in the directory, including earlier ranges.
    # Persistent workers share a fresh shard and validate it at finalization.
    allowed = {recipes.recipe_key(r) for r in pool}
    for path in (root/'metadata').glob('row_*.json'):
        index = int(path.stem[4:])
        try:
            row = json.loads(path.read_text())
            direction.verify_mixed_row(row, index)
            if recipes.recipe_key(row) not in allowed:
                raise ValueError(f'Recipe outside the selected {a.split} pool')
            if not start <= index < start+count:
                image = root/row['image']
                if not image.is_file() or not image.stat().st_size:
                    raise ValueError(f'Missing image outside the requested range: {image}')
        except (KeyError, ValueError) as exc:
            raise ValueError(f'Cannot reuse {path}: {exc}. Use a fresh --out directory.') from exc

def render_range(out_dir,start,count):
    global root,_FIXED_SHOOT
    root=Path(out_dir).resolve()
    for subdir in ('images','metadata'):
        (root/subdir).mkdir(parents=True,exist_ok=True)
    if a.mixed and not a.worker_stdin and not a.poses_only:
        check_mixed_resume(root, start, count)
    if a.save:(root/'scenes').mkdir(exist_ok=True)
    if a.qa:(root/'qa').mkdir(exist_ok=True)
    if a.a2:
        import pose_a2
        fixture_shoot=prepare(0)
        fixture_row,plug,socket,fixed,jaws=fixture_shoot(0,0)
        foot=[v.co.copy() for ob in plug if ob.type=='MESH'
              for v in ob.evaluated_get(g.graph).data.vertices if abs(v.co.z)<.0001]
        apply_render_prefs()
    shoot=_FIXED_SHOOT if a.fixed_scene else None
    for i in range(start,start+count):
        started=time.perf_counter()
        if not a.fixed_scene and (not a.mixed or i%a.views_per_scene==0):shoot=None
        meta = root/'metadata'/f'row_{i}.json'
        image = root/'images'/f'{i:06}.png'
        if a.split and not a.poses_only and meta.is_file() and image.is_file() and image.stat().st_size:
            continue
        attempts=68 if a.mixed else 24 if a.split else 1
        for retry in range(attempts):
            if a.a2:
                row=pose_a2.pose(fixture_row,a.split,i,foot,socket,fixed,place,fixture_shoot.occupancy)
                break
            try:
                fresh=shoot is None
                if fresh:
                    shoot=prepare(i,retry)
                    if a.mixed:apply_render_prefs()
                    if a.fixed_scene:_FIXED_SHOOT=shoot
                prepared=time.perf_counter()
                row,plug,socket,fixed,jaws=shoot(i,retry)
                break
            except (RuntimeError,ValueError) as exc:
                if not a.fixed_scene:shoot=None
                if retry==attempts-1:raise
                print('RETRY',i,retry,exc,flush=True)
        if a.poses_only:
            print('POSE',i,row['pixel_bin'],row['angle_bin'],row['visible_rim'],row['plug'],row['carrier'],flush=True)
            continue
        if a.sweep or a.grasp_pair:
            pose=[row[key] for key in ('camera_in_gripper_mm','xy_mm','yaw_deg','shift','focal_mm')]
            if i==start:baseline=pose
            elif pose!=baseline:raise RuntimeError('No shared visible view for sweep; select another --seed')
        if a.experiment_a:
            # Fixed wrist frame: move the entire rear panel, not the lights or camera.
            row['plane_to_world']=list(map(list,Matrix.Identity(4)))
        else:mount.mount(row)
        if a.mixed:
            direction.verify_mixed_row(row, i)
        if a.save:
            bpy.ops.file.pack_all()
            bpy.ops.wm.save_as_mainfile(filepath=str(root/'scenes'/(str(i)+'_'+row['family']+'.blend')))
        g.sc.render.filepath=str(root/row['image'])
        rendering=time.perf_counter()
        bpy.ops.render.render(write_still=True)
        if a.mixed and not a.worker_stdin:
            print('TIMING',i,'new' if fresh else 'reuse',round(prepared-started,3),
                  round(rendering-prepared,3),round(time.perf_counter()-rendering,3),flush=True)
        pending = meta.with_suffix('.tmp')
        pending.write_text(json.dumps(row))
        pending.replace(meta)
        if a.wide_reference and row['view_mode']=='narrow':
            g.cam.data.lens=32
            g.sc.render.filepath=str(root/'wide'/f'{i:06}.png')
            bpy.ops.render.render(write_still=True)
            g.cam.data.lens=row['focal_mm']
        if i<18 and not a.split: mount.overview(row,root,i)
        if a.qa:
            groups={}
            for label,objects in [('gripper',jaws),('plug',[o for o in plug if o not in jaws]),('socket',socket),('device',[o for o in fixed if o not in socket])]:
                groups[label]=[o for o in objects if o.type=='MESH']
            reports=assembly_qa.check(groups,qa_check)
            (root/'qa'/f'qa_{i}.json').write_text(json.dumps(reports,indent=2))
            if i==start or a.grasp_pair:
                for mode in ['random','wire']:
                    review_shots.run(objects=[o.name for o in (*plug,*socket)],mode=mode,res=240,out=str(root/'qa'/(mode+('_'+row['grasp_axis'] if a.grasp_pair else '')+'.png')))
    if not a.worker_stdin and not a.poses_only:
        (root/'truth.jsonl').write_text(''.join(p.read_text()+'\n' for p in sorted((root/'metadata').glob('row_*.json'),key=lambda p:int(p.stem[4:]))))

if a.worker_stdin:
    if a.optix and not a.poses_only:configure_gpu()
    print('@@READY',flush=True)
    for line in sys.stdin:
        line=line.strip()
        if not line:continue
        task=json.loads(line)
        tid=task['id']
        if 'views_per_scene' in task:a.views_per_scene=int(task['views_per_scene'])
        if a.fixed_scene and a.split!=task['split']:_FIXED_SHOOT=None
        set_split_context(task['split'],task['job_seed'])
        render_range(task['out'],int(task['start']),int(task['count']))
        print(f'@@DONE {tid}',flush=True)
else:
    render_range(a.out,a.start,a.count)





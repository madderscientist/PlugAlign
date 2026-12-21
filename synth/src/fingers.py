"""Original visual meshes only. Frame mappings in mm, no fitted shape or scaling."""
import random
from hand_mesh import ROOT,read
import bpy,bmesh
from mathutils import Matrix,Vector
from mathutils.bvhtree import BVHTree
from recipes import MODELS
import generate as g
import rich

# Physically grounded linear-RGB finishes (under Cycles AgX) covering common real
# robot fingers: 3D-printed PLA/PA12 (white/ivory/grey/colored), nylon, and anodized/raw aluminum.
# Tuple: (label, weight, (r_lo, r_hi), (g_lo, g_hi), (b_lo, b_hi), metal_range, rough_range, neutral)
_BODY_FINISHES = (
    ('black_polymer', 45, (0.018, 0.055), (0.020, 0.058), (0.022, 0.062), (0.00, 0.00), (0.32, 0.52), True),
    ('slate_polymer',  6, (0.10, 0.22), (0.11, 0.23), (0.12, 0.25), (0.00, 0.00), (0.34, 0.52), True),
    ('gunmetal_alu',   5, (0.14, 0.30), (0.15, 0.32), (0.17, 0.35), (0.68, 0.88), (0.24, 0.40), True),
    ('white_3dp',     13, (0.72, 0.88), (0.72, 0.88), (0.70, 0.86), (0.00, 0.00), (0.30, 0.50), True),
    ('ivory_3dp',      5, (0.62, 0.78), (0.58, 0.74), (0.48, 0.64), (0.00, 0.00), (0.34, 0.52), False),
    ('silver_alu',     9, (0.54, 0.78), (0.56, 0.80), (0.59, 0.82), (0.76, 0.94), (0.20, 0.38), True),
    ('light_grey',     7, (0.34, 0.56), (0.35, 0.57), (0.36, 0.58), (0.00, 0.00), (0.34, 0.54), True),
    ('blue_finger',    3, (0.03, 0.11), (0.10, 0.28), (0.35, 0.62), (0.00, 0.65), (0.28, 0.48), False),
    ('orange_finger',  3, (0.54, 0.80), (0.14, 0.30), (0.02, 0.07), (0.00, 0.55), (0.30, 0.48), False),
    ('red_finger',     2, (0.42, 0.68), (0.04, 0.10), (0.03, 0.08), (0.00, 0.60), (0.28, 0.48), False),
    ('teal_finger',    2, (0.04, 0.14), (0.28, 0.50), (0.18, 0.36), (0.00, 0.55), (0.30, 0.48), False),
)

_PAD_FINISHES = (
    ('black_pad',     60, (0.016, 0.045), (0.018, 0.048), (0.020, 0.052), (0.00, 0.00), (0.42, 0.68), True),
    ('grey_pad',      18, (0.18, 0.42), (0.19, 0.43), (0.20, 0.44), (0.00, 0.00), (0.42, 0.65), True),
    ('white_tpu',      8, (0.68, 0.84), (0.68, 0.84), (0.66, 0.82), (0.00, 0.00), (0.38, 0.58), True),
    ('blue_silicone',  8, (0.03, 0.12), (0.16, 0.36), (0.34, 0.58), (0.00, 0.00), (0.40, 0.62), False),
    ('red_silicone',   6, (0.48, 0.74), (0.08, 0.22), (0.02, 0.07), (0.00, 0.00), (0.40, 0.62), False),
)

LAST_FINISH = 'default'


def _sample_material(table, prefix, rng):
    weights = [row[1] for row in table]
    label, _, rr, gr, br, mr, ro, neutral = rng.choices(table, weights=weights, k=1)[0]
    if neutral:
        base = rng.uniform(rr[0], rr[1])
        rgb = (
            max(0.01, min(0.95, base + rng.uniform(-0.02, 0.02))),
            max(0.01, min(0.95, base + rng.uniform(-0.02, 0.02))),
            max(0.01, min(0.95, base + rng.uniform(-0.025, 0.025))),
        )
    else:
        rgb = (rng.uniform(*rr), rng.uniform(*gr), rng.uniform(*br))
    if mr[1] > 0.0 and mr[0] == 0.0:
        metal = rng.uniform(0.50, mr[1]) if rng.random() < 0.4 else 0.0
    else:
        metal = rng.uniform(*mr)
    rough = rng.uniform(*ro)
    mat = g.mat(f'{prefix}_{label}', rgb, metal, rough)
    rich.grain(mat, rng, metal > 0.4)
    return label, mat

# Each entry: paths relative to model assets, material slots, source -> grasp frame.
# First coordinate is signed lateral distance from the contact plane.
PARTS={
 'robotiq':('pad.stl silicone_pad.stl','ab',lambda x,y,z,s:(s*(6.6+y),-s*x,z)),
 'panda':('finger_0.obj finger_1.obj','ab',lambda x,y,z,s:(s*(y+.08),s*x,53.90-z)),
 'xarm':('{side}_finger.stl','b',lambda x,y,z,s:(s*26+y,x,61-z)),
 'lite6':('visual/gripper_lite_{side}_finger_narrow.stl','b',lambda x,y,z,s:(y,x,27.1-z)),
 'rby1':('EE_FINGER_0.obj EE_FINGER_1.obj','ab',lambda x,y,z,s:(s*(x+3),s*y,z+60.5)),
 'vx300s':('vx300s_10_gripper_finger.stl','b',lambda x,y,z,s:(s*(-44-x),s*y,108.2-z)),
 'wxai':('meshes/wxai/gripper_{side}.obj','b',lambda x,y,z,s:(s*22.97+y,z,69.56-x)),
 'aloha':('vx300s_8_custom_finger_{side}.stl','b',lambda x,y,z,s:(x-(32.99 if s>0 else -32.83),3.5-y,111.14-z)),
 'tiago':('gripper/gripper_finger_link.stl','b',lambda x,y,z,s:(s*x,s*y,z+218.75)),
}
_CACHE={}

def _cleaned_local_mesh(style,s,name,convert):
    key=(style,s,name)
    cached=_CACHE.get(key)
    if cached is not None:
        return cached
    side='left' if (s>0)!=(style=='lite6') else 'right'
    rel=MODELS[style]+'/assets/'+name.format(side=side)
    p=ROOT/rel
    verts,faces=read(p)
    scale=1 if style in ('robotiq','vx300s') else 1000
    coords=[convert(*(t*scale for t in v),s) for v in verts]
    mesh=bpy.data.meshes.new('_tmp_finger')
    mesh.from_pydata(coords,[],faces)
    mesh.validate()
    bm=bmesh.new()
    bm.from_mesh(mesh)
    bmesh.ops.remove_doubles(bm,verts=list(bm.verts),dist=.0001)
    bmesh.ops.dissolve_degenerate(bm,edges=list(bm.edges),dist=.00001)
    bmesh.ops.recalc_face_normals(bm,faces=list(bm.faces))
    bm.verts.ensure_lookup_table()
    clean_verts=[tuple(v.co) for v in bm.verts]
    clean_faces=[tuple(v.index for v in f.verts) for f in bm.faces]
    bm.free()
    bpy.data.meshes.remove(mesh)
    cached=(rel,p.stem,clean_verts,clean_faces)
    _CACHE[key]=cached
    return cached

def build(style,grip,z,width,rng=None):
    global LAST_FINISH
    paths,slots,convert=PARTS[style]
    if rng is None:
        palette={'a':g.mat('Satin metal',(.53,.56,.59),.72,.34),
                 'b':g.mat('Dark polymer',(.021,.023,.026),0,.46)}
        LAST_FINISH='default'
    elif slots=='b':
        body_lbl,body_mat=_sample_material(_BODY_FINISHES,'FingerBody',rng)
        palette={'b':body_mat}
        LAST_FINISH=body_lbl
    else:
        body_lbl,body_mat=_sample_material(_BODY_FINISHES,'FingerBody',rng)
        pad_lbl,pad_mat=_sample_material(_PAD_FINISHES,'FingerPad',rng)
        palette={'a':body_mat,'b':pad_mat}
        LAST_FINISH=f'{body_lbl}+{pad_lbl}'
    files=[]
    for s in (-1,1):
        shift=Matrix.Translation((s*grip,0,z))
        for name,slot in zip(paths.split(),slots,strict=True):
            rel,stem,verts,faces=_cleaned_local_mesh(style,s,name,convert)
            files.append(rel)
            mesh=bpy.data.meshes.new(stem)
            mesh.from_pydata(verts,[],faces)
            mesh.transform(shift)
            mesh.update()
            ob=bpy.data.objects.new(style+' '+stem,mesh)
            ob['source_mesh']=rel
            g.group.objects.link(ob)
            mesh.materials.append(palette[slot])
    return sorted(set(files))


def seat(jaws, body, axis, gap, z):
    """Seat the actual finger pads, including the Panda's central V grooves.

    The imported pads are not perfectly symmetric. Seat each rigid finger
    on its own side without translating the connector or its mating origin.
    """
    bpy.context.view_layer.update()
    unit=Vector((1,0,0) if axis=='x' else (0,1,0))
    verts,faces=[],[]
    for ob in body:
        if ob.type!='MESH' or max(pt[2] for pt in ob.bound_box)<z-.02:continue
        mesh=ob.evaluated_get(g.graph).data
        start=len(verts)
        verts.extend(v.co.copy() for v in mesh.vertices)
        faces.extend(tuple(start+i for i in p.vertices) for p in mesh.polygons)
    pads={s:[BVHTree.FromObject(o,g.graph) for o in jaws if o['finger_side']==s]
          for s in (-1,1)}
    def contact(s,offset):
        shift=unit*(s*offset)
        moved=BVHTree.FromPolygons([v-shift for v in verts],faces)
        return any(pad.overlap(moved) for pad in pads[s])
    # Standard flat pads are calibrated to within 0.005 mm. In a V groove
    # the first point of contact can be considerably farther in.
    offsets=[]
    for s in (-1,1):
        if contact(s,-.012) and not contact(s,.006):
            offsets.append(0.)
            continue
        lo,hi=-min(2.,gap*.3),.1
        if contact(s,hi) or not contact(s,lo):raise ValueError('Unseated finger: '+str(s))
        for _ in range(11):
            mid=(lo+hi)/2
            if contact(s,mid):lo=mid
            else:hi=mid
        offsets.append(hi)
    for ob in jaws:
        side=ob['finger_side']
        shift=offsets[int(side>0)]
        ob['pad_shift_mm']=shift
        if shift:ob.data.transform(Matrix.Translation(unit*(side*shift)))
    return gap+sum(offsets)

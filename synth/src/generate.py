"""Blender background generator. One scene unit = 1 mm."""
import math, bpy, sys, argparse, json, random, struct
from math import sin, cos, pi, radians
from mathutils import Vector
from pathlib import Path
from bpy_extras.object_utils import world_to_camera_view

P = argparse.ArgumentParser()
P.add_argument('--out', default='output/runs/shapes')
P.add_argument('--start', type=int, default=0)
P.add_argument('--count', type=int, default=18)
P.add_argument('--seed', type=int, default=42)
P.add_argument('--samples', type=int, default=32)
P.add_argument('--qa', type=Path)
P.add_argument('--rich', action=argparse.BooleanOptionalAction,default=True)
P.add_argument('--save', action='store_true')
P.add_argument('--robotiq', action='store_true', help='Use downloaded 2F-85 pad meshes')
args = P.parse_args(sys.argv[sys.argv.index('--')+1:] if __name__=='__main__' else [])
root = Path(args.out).resolve()
if __name__=='__main__': (root/'images').mkdir(parents=True, exist_ok=True)
W,H = 640,480
V = Vector

def rect(w,h,r=0):
    x,y=w/2,h/2
    if not r: return [(-x,-y),(x,-y),(x,y),(-x,y)]
    return [(i*(x-r)+r*cos(a+k*pi/12), j*(y-r)+r*sin(a+k*pi/12))
            for i,j,a in [(1,1,0),(-1,1,pi/2),(-1,-1,pi),(1,-1,3*pi/2)]
            for k in range(7)]

def transform(pts,x=0,y=0,a=0):
    return [(x+u*cos(a)-v*sin(a),y+u*sin(a)+v*cos(a)) for u,v in pts]

def regular(n,r):
    return [(r*cos(2*pi*i/n),r*sin(2*pi*i/n)) for i in range(n)]

def pins(n,spacing):
    return [transform(regular(24,0.65),(i-(n-1)/2)*spacing) for i in range(n)]

# Cross sections in the plug's contact frame. Dimensions are visual proxies.
profiles = {
 'USB-C':[rect(8.3,2.5,1.21)], 'USB-A':[rect(12,4.5)],
 'USB-B':[[(-4,-3.5),(4,-3.5),(4,2),(2.5,3.5),(-2.5,3.5),(-4,2)]],
 'Micro-B':[[(-3.4,-1.1),(3.4,-1.1),(3.4,.35),(2.65,1.1),(-2.65,1.1),(-3.4,.35)]],
 'Mini-B':[[(-3.4,-1.5),(3.4,-1.5),(3.4,0),(2.6,1.5),(-2.6,1.5),(-3.4,0)]],
 'SFP':[rect(13.4,8.5)], 'RJ45':[[(-5.8,-3.3),(5.8,-3.3),(5.8,3.3),(2,3.3),(2,5),(-2,5),(-2,3.3),(-5.8,3.3)]],
 'AC-2':[transform(rect(1.5,6),x) for x in (-6.35,6.35)],
 'AC-3':[transform(rect(1.6,6),i*6.8,-3,i*pi/6) for i in (-1,1)]+[transform(rect(1.6,6),0,7)],
 'Key':[[(-4,-1),(4,-1),(4,1),(1,1),(1,.3),(-1,.3),(-1,1),(-4,1)]],
 'LC':[rect(4.5,4.5),transform(rect(2.4,1),0,3)],
 'SC':[rect(8.8,7.5),transform(rect(2,1),0,4.6)],
 'HDMI':[[(-5,-2.2),(5,-2.2),(6.9,-.3),(6.9,2.2),(-6.9,2.2),(-6.9,-.3)]],
 'DIN-3':[transform(regular(20,.85),x,y) for x,y in [(-4,0),(4,0),(0,4)]],
 'Header-4':pins(4,2.54),'Hex':[regular(6,5)],'Triangle':[regular(3,5)],'Cross':[
 [(-1,-5),(1,-5),(1,-1),(5,-1),(5,1),(1,1),(1,5),(-1,5),(-1,1),(-5,1),(-5,-1),(-1,-1)]]}
def mat(name,c,metal=0,rough=.4):
    m=bpy.data.materials.new(name)
    m.diffuse_color=(*c,1)
    if bpy.app.version < (5,0,0): m.use_nodes=True
    bs=m.node_tree.nodes.get('Principled BSDF')
    bs.inputs['Base Color'].default_value=(*c,1)
    bs.inputs['Metallic'].default_value=metal
    bs.inputs['Roughness'].default_value=rough
    return m

def part(name,p,z,t,m):
    n=len(p)
    mesh=bpy.data.meshes.new(name)
    mesh.from_pydata([(x,y,h) for h in (z,t) for x,y in p],[],
        [list(reversed(range(n))),list(range(n,2*n))]+
        [(i,(i+1)%n,(i+1)%n+n,i+n) for i in range(n)])
    mesh.update()
    ob=bpy.data.objects.new(name,mesh)
    group.objects.link(ob)
    mesh.materials.append(m)
    return ob

def cut(ob,tool):
    mod=ob.modifiers.new('Opening','BOOLEAN')
    mod.object=tool
    mod.operation='DIFFERENCE'
    mod.solver='EXACT'
    bpy.context.view_layer.objects.active=ob
    bpy.ops.object.modifier_apply(modifier=mod.name)
    bpy.data.objects.remove(tool,do_unlink=True)

def bevel(ob,w):
    mod=ob.modifiers.new('Edge','BEVEL')
    mod.width=w
    mod.segments=3
    mod.harden_normals=True

def real_pad(sign,width,z,m):
    base=Path(__file__).resolve().parents[1]/'assets/hands/robotiq_2f85/assets'
    for fn,material in [('pad',m[0]),('silicone_pad',m[1])]:
        vertices={}
        faces=[]
        for tri in struct.iter_unpack('<12fH',(base/(fn+'.stl')).read_bytes()[84:]):
            face=[]
            for j in (3,6,9):
                a,b,c=tri[j:j+3]
                key=(sign*(width/2+6.6+b),-sign*a,z+c)
                face.append(vertices.setdefault(key,len(vertices)))
            faces.append(face)
        mesh=bpy.data.meshes.new(fn)
        mesh.from_pydata(list(vertices),[],faces)
        mesh.update()
        obj=bpy.data.objects.new(fn,mesh)
        group.objects.link(obj)
        mesh.materials.append(material)
        obj['finger_side']=sign

def _screen_bbox(objs,cam_mat,f,sx,sy):
    loc=cam_mat.translation
    c0,c1,c2=cam_mat.col[0].xyz,cam_mat.col[1].xyz,cam_mat.col[2].xyz
    x0,y0,x1,y1=W,H,0.0,0.0
    for ob in objs:
        mw=ob.matrix_world
        for corner in ob.bound_box:
            d=(mw@V(corner))-loc
            Z=d.dot(c2)
            if Z>=-.01:
                return 0,0,W,H
            u=320.0-640.0*sx-f*d.dot(c0)/Z
            v=240.0+640.0*sy+f*d.dot(c1)/Z
            if u<x0:x0=u
            if u>x1:x1=u
            if v<y0:y0=v
            if v>y1:y1=v
    if x1<0 or y1<0 or x0>=W or y0>=H:
        return None
    return max(0,x0),max(0,y0),min(W,x1),min(H,y1)

def wrist_visibility(jaws,body,z,min_front_ratio=.012):
    # Test the rendered line of sight, including perspective, roll and sensor shift.
    u,v=uv((0,0,0))
    if not (10<u<W-10 and 10<v<H-10):return None
    cam_mat=cam.matrix_world
    f=W*cam.data.lens/cam.data.sensor_width
    sx,sy=cam.data.shift_x,cam.data.shift_y
    bb_box=_screen_bbox(body,cam_mat,f,sx,sy)
    if bb_box is None:return None
    tr,br,bl,tl=cam.data.view_frame(scene=sc)
    rot=cam_mat.to_3x3()
    loc=cam.location
    ray_cast=sc.ray_cast
    origin=rot@tl
    dx_v=(rot@(tr-tl))/W
    dy_v=(rot@(bl-tl))/H
    def first(x,y):
        d=origin+dx_v*x+dy_v*y
        _,point,_,_,obj,_=ray_cast(graph,loc,d.normalized())
        return obj,point
    # The physical centre may be empty (e.g. between pins); reject finger hits only.
    if any(first(u+dx,v+dy)[0] in jaws for dx in (-6,0,6) for dy in (-6,0,6)):return None
    total=(W//10)*(H//12)
    min_front=min_front_ratio*total
    all_ys=range(6,H,12)
    bb_ys=[y for y in all_ys if bb_box[1]-1<=y<=bb_box[3]+1]
    if len(bb_ys)<2:return None
    bb_x_cols=max(1,sum(1 for x in range(5,W,10) if bb_box[0]-1<=x<=bb_box[2]+1))
    hits=[0,0]
    front=0
    gap_rows=0
    # Phase 1: only rows intersecting the plug body can contribute to front or gap_rows.
    ny=len(bb_ys)
    for row_idx,y in enumerate(bb_ys):
        side=run=0
        seen=False
        row_origin=origin+dy_v*y
        for x in range(5,W,10):
            _,point,_,_,obj,_=ray_cast(graph,loc,(row_origin+dx_v*x).normalized())
            if obj in jaws:
                new=obj['finger_side']
                hits[new>0]+=1
                if side==-new and run>=2:seen=True
                side=new
                run=0
            elif obj in body:
                front+=point.z<z
                if side:run+=1
        gap_rows+=seen
        rows_left=ny-row_idx-1
        if gap_rows+rows_left<2 or front+rows_left*bb_x_cols<min_front:return None
    if gap_rows<2 or front<min_front:return None
    # Phase 2: accepted pose — fill exact finger_fractions on remaining rows.
    bb_set=set(bb_ys)
    for y in all_ys:
        if y in bb_set:continue
        row_origin=origin+dy_v*y
        for x in range(5,W,10):
            _,point,_,_,obj,_=ray_cast(graph,loc,(row_origin+dx_v*x).normalized())
            if obj in jaws:
                hits[obj['finger_side']>0]+=1
    return [n/total for n in hits],front/total,gap_rows

def uv(p):
    q=world_to_camera_view(sc,cam,V(p))
    return [q.x*W,(1-q.y)*H]

def visible(p):
    q=V(p)-cam.location
    return not sc.ray_cast(graph,cam.location,q.normalized(),distance=q.length-.015)[0]

def inside(pt,p):
    x,y=pt
    return sum((a[1]>y)!=(b[1]>y) and x<(b[0]-a[0])*(y-a[1])/(b[1]-a[1])+a[0]
               for a,b in zip(p,p[1:]+p[:1]))%2

def port(p,gap):
    # Intersect adjacent offset lines. Unlike scaling this also clears internal keys.
    normals=[]
    for a,b in zip(p,p[1:]+p[:1]):
        normals.append(V((b[1]-a[1],a[0]-b[0])).normalized())
    for _ in range(10):
        out=[]
        for i,q in enumerate(p):
            a,b=normals[i-1],normals[i]
            out.append(tuple(V(q)+(a+b)*(gap/(1+a.dot(b)))))
        if all((V(out[(i+1)%len(p)])-V(out[i])).dot(V(p[(i+1)%len(p)])-V(q))>0
               and inside(q,out) for i,q in enumerate(p)):
            return out
        gap*=.5
    raise ValueError('Infeasible port clearance')

def setup(name):
    global sc,group,cam,graph
    sc=bpy.context.scene
    # Clear scene data-blocks without resetting Cycles preferences or cached images.
    sc.world=None
    sc.camera=None
    for col in list(sc.collection.children):
        sc.collection.children.unlink(col)
    for col_name in ('objects','collections','meshes','curves','materials','lights','cameras','worlds'):
        data_col=getattr(bpy.data,col_name)
        if len(data_col):
            bpy.data.batch_remove(list(data_col))
    sc.unit_settings.system='METRIC'
    sc.unit_settings.scale_length=.001
    group=bpy.data.collections.new(name)
    sc.collection.children.link(group)
    sc.render.engine='CYCLES'
    sc.cycles.samples=args.samples
    sc.cycles.use_denoising=True
    if sc.cycles.denoiser!='OPENIMAGEDENOISE':
        sc.cycles.denoiser='OPENIMAGEDENOISE'
    sc.cycles.max_bounces=4
    sc.render.resolution_x,sc.render.resolution_y=W,H
    sc.render.resolution_percentage=100
    sc.render.image_settings.color_mode='RGB'
    sc.world=bpy.data.worlds.new('Fill')
    sc.world.color=(.42,.45,.5)
    for i in range(2):
        light=bpy.data.lights.new('Softbox','AREA')
        light.energy=R.uniform(26000,80000)
        light.size=R.uniform(25,90)
        ob=bpy.data.objects.new('Light',light)
        group.objects.link(ob)
        ob.location=(R.uniform(-60,60),(-1)**i*45,R.uniform(45,85))
        ob.rotation_euler=(-ob.location).to_track_quat('-Z','Y').to_euler()
    cam=bpy.data.objects.new('Wrist',bpy.data.cameras.new('Lens'))
    group.objects.link(cam)
    sc.camera=cam
    graph=bpy.context.evaluated_depsgraph_get()


def hardware(panel,size,dx,dy,angle,materials):
    alloy,rubber,plastic=materials
    # Lay out hardware in the panel frame, outside both mating footprints.
    a=radians(angle)
    pitch=size*.67
    def pos(i,j):
        return transform([(i*pitch,j*pitch)],dx,dy,a)[0]
    def local(p,x,y):
        return transform(p,x,y,a)
    style=R.choice(['rack','instrument','vented','patchbay'])
    ink=mat('Screen print',R.choice([(.85,.84,.78),(.025,.028,.03),(.78,.35,.018)]))
    for i in range(-4,5):
        for j in range(-3,4):
            x,y=pos(i,j)
            if math.hypot(x,y)<size*1.09 or math.hypot(i,j)<1.54: continue
            X,Y=uv((x,y,0))
            if not (-100<X<W+100 and -100<Y<H+100): continue
            t=R.random()
            if t<.18:
                r=R.uniform(.105,.177)*size
                bolt=part('Socket cap',transform(regular(24,r),x,y),0,r*.34,alloy)
                cut(bolt,part('Drive',transform(regular(6,r*.48),x,y,R.random()),r*.06,r,alloy))
                bevel(bolt,.045)
            elif t<.54 and style in ('patchbay','rack'):
                outer=local(rect(.52*size,.36*size,.045*size),x,y)
                jack=part('Adjacent socket',outer,0,.44,rubber)
                cut(jack,part('Through',local(rect(.43*size,.26*size),x,y),-1,1,rubber))
                bevel(jack,.06)
                cut(panel,part('Recess',local(rect(.42*size,.25*size),x,y),-5,1,rubber))
                for k in range(5):
                    px,py=pos(i+(k-2)*.092,j+.12)
                    part('Contact',local(rect(.028*size,.089*size),px,py),-4,-.45,alloy)
            elif t<.71 and style!='instrument':
                for k in [-1,0,1]:
                    px,py=pos(i,j+.185*k)
                    cut(panel,part('Vent',local(rect(.42*size,.063*size),px,py),-5,1,rubber))
            elif t<.88:
                for k in range(6):
                    px,py=pos(i+(k-2.5)*.12,j)
                    part('Index',local(rect(size*.013,size*(.15 if k==0 else .069)),px,py),0,.012,ink)
    return style

def build(name,index):
    setup(name)
    detail={}
    if args.rich:
        sys.path.insert(0,str(Path(__file__).resolve().parent))
        import rich
    shapes=profiles[name] if name in profiles else rich.novel(R,name)
    u=R.uniform
    choice=R.choice
    span=max(abs(x) for p in shapes for x,y in p)*2
    depth=max(abs(y) for p in shapes for x,y in p)*2
    size=max(span,depth,7)
    finish=choice(['steel','graphite','ivory','green','blue','tan'])
    palette={'steel':(.41,.44,.48),'graphite':(.06,.065,.07),'ivory':(.74,.69,.61),
             'green':(.34,.66,.025),'blue':(.025,.19,.34),'tan':(.42,.23,.1)}
    plate=mat(finish,palette[finish],.68 if finish=='steel' else .03,u(.23,.65))
    rubber=mat('Pads',(.022,.024,.028))
    body=mat('Housing',choice(list(palette.values())))
    alloy=mat('Alloy',choice([(.56,.57,.6),(.72,.45,.17),(.32,.36,.4)]),.86,.27)
    plastic=mat('Tongue',choice([(.018,.02,.023),(.025,.18,.54),(.8,.76,.69)]))
    jaws=mat('Jaw',choice([(.24,.27,.32),(.62,.62,.61),(.04,.04,.05)]),.48)
    if args.rich:
        detail=rich.look(sc,plate,[alloy,jaws,rubber,body,plastic],R,index+args.seed)
        detail['contours_mm']=shapes
        finish=detail['texture']
    length=u(.72,1.18)*size
    width=span+u(2,5)
    thick=depth+u(2,5)
    for i,p in enumerate(shapes):
        tip=part('Tip',p,0,length,alloy)
        if name in ('USB-C','USB-A','USB-B','Micro-B','Mini-B','HDMI','SFP'):
            inner=[(x*.92,y*.77) for x,y in p]
            cut(tip,part('Core',inner,-1,length+1,alloy))
            part('Insert',[(x*.94,y*.53) for x,y in inner],.65,length,plastic)
        bevel(tip,.065)
    bevel(part('Housing',rect(width,thick,.8),length,length+size*2.7,body),.32)
    if args.rich:
        # Raised moulded grip strips and contrasting band
        for j in range(R.randint(2,6)):
            z=length+size*(.16+.14*j)
            for side in [-1,1]:
                rib=part('Moulding',transform(rect(width*.68,.3,.12),0,side*(thick/2+.15)),z,z+.36,body if j else rubber)
                bevel(rib,.075)
        for i in [-1,1]:
            rail=part('Crimp',transform(rect(width*.14,.2),i*width*.29,-thick/2-.1),length+.07,length+.12*size,alloy)
            bevel(rail,.04)
    grasp_body={o for o in group.objects if o.type=='MESH'}
    style='2F85'
    for sign in (-1,1):
        real_pad(sign,width,length+size*.42,(jaws,rubber))
    pads={o for o in group.objects if o.type=='MESH'}-grasp_body
    # Contact and visibility are evaluated before adding the plate.
    outlines=[port(p,u(.065,.14)) for p in shapes] if args.rich else None
    if outlines: detail['ports_mm']=outlines
    for trial in range(300):
        angle=u(-45,45)
        phi=u(-pi,pi)
        dist=size*u(.09,1.65)
        dx,dy=dist*cos(phi),dist*sin(phi)
        holes=[]
        for idx,p in enumerate(shapes):
            if outlines:
                holes.append(transform(outlines[idx],dx,dy,radians(angle)))
                continue
            cx=sum(x for x,y in p)/len(p)
            cy=sum(y for x,y in p)/len(p)
            holes.append(transform([(cx+1.07*(x-cx),cy+1.07*(y-cy)) for x,y in p],dx,dy,radians(angle)))
        if not any(not any(inside(q,h) for h in holes) for p in shapes for q in p): continue
        offset=u(-65,65)
        az=radians(offset)+choice([0,pi])
        el=u(.48,1.08)
        radius=u(3.7,6.3)*size
        cam.location=V((sin(az)*cos(el),-cos(az)*cos(el),sin(el)))*radius
        aim=V((u(-.07,.07)*min(width,size),0,u(.22,.58)*length))
        cam.rotation_euler=(aim-cam.location).to_track_quat('-Z','Y').to_euler()
        cam.rotation_euler.rotate_axis('Z',u(-.36,.36))
        cam.data.lens=u(29,53)
        cam.data.shift_x=u(-.09,.09)
        cam.data.shift_y=u(-.075,.075)
        bpy.context.view_layer.update()
        pts=[uv((*q,0)) for p in shapes+holes for q in p]
        if not all(10<x<W-10 and 10<y<H-10 for x,y in pts): continue
        rim=[]
        for h in holes:
            cx=sum(x for x,y in h)/len(h)
            cy=sum(y for x,y in h)/len(h)
            rim.extend((x*.96+cx*.04,y*.96+cy*.04,.001) for x,y in h)
            if len(holes)>1 and not visible((cx,cy,.001)): break
        if len(rim)!=sum(map(len,holes)) or (len(holes)>1 and not visible((cx,cy,.001))): continue
        vis=sum(map(visible,rim))/len(rim)
        if vis<.45: continue
        if not any(visible((x,y,.25)) for p in shapes for x,y in p): continue
        metrics=wrist_visibility(pads,grasp_body,length+size*.42)
        if not metrics:continue
        break
    else: raise PoseRejected('No visible pose')
    panel=part('Panel',rect(300,300),-4,0,plate)
    for h in holes: cut(panel,part('Tool',h,-5,1,plate))
    if args.rich:
        detail['layout']=hardware(panel,size,dx,dy,angle,(alloy,rubber,plastic))
        bpy.context.view_layer.update()
        # Test above the finished surface so the plate itself is not counted as an occluder.
        vis=sum(map(visible,rim))/len(rim)
        if vis<.45 or not any(visible((x,y,.25)) for p in shapes for x,y in p):
            raise PoseRejected('Hardware occludes contact; resample')
    elif len(holes)==1: bevel(panel,.09)
    part('Cavity',rect(298,298),-6,-4,rubber)
    bpy.context.view_layer.update()
    p=uv((0,0,0))
    q=uv((dx,dy,0))
    delta=[b-a for a,b in zip(p,q)]
    return dict(**detail,family=name,gripper=style,gap_offset_deg=offset,gap_rows=metrics[2],surface=finish,tip_px=p,target_px=q,
                delta_px=delta,delta_1000=[1000*delta[0]/W,1000*delta[1]/H],
                xy_mm=[dx,dy],yaw_deg=angle,visible_rim=vis,
                camera_world_mm=[list(row) for row in cam.matrix_world],
                focal_mm=cam.data.lens,sensor_mm=cam.data.sensor_width,
                shift=[cam.data.shift_x,cam.data.shift_y],resolution=[W,H])

class PoseRejected(Exception):
    pass

def run():
    global R
    with (root/'truth.jsonl').open('w',encoding='utf8') as log:
        for i in range(args.start,args.start+args.count):
            name=list(profiles)[i%len(profiles)]
            if args.rich:
                variants=['Spline','Polar','Blade','Array']
                name=variants[(i//2)%4] if i%2==0 else list(profiles)[(i//2)%len(profiles)]
            for retry in range(12):
                seed=args.seed+i+retry*1000000007
                R=random.Random(seed)
                try:
                    row=build(name,i)
                    break
                except PoseRejected:
                    if retry==11: raise
            row.update(seed=seed,image=f'images/{i:06}.png')
            if args.save and i==0:
                if args.rich: bpy.ops.file.pack_all()
                bpy.ops.wm.save_as_mainfile(filepath=str(root/'sample.blend'))
            sc.render.filepath=str(root/row['image'])
            bpy.ops.render.render(write_still=True)
            print(json.dumps(row),file=log,flush=True)
            if args.qa:
                sys.path.insert(0,str(args.qa))
                import qa_check,review_shots
                result=qa_check.run(profile='render',uv=False)
                (root/f'qa_{i}.json').write_text(json.dumps(result,indent=2))
                if i==0:
                    names=[o.name for o in group.objects if o.type=='MESH' and o.name not in ('Panel','Cavity')]
                    for mode in ['random','wire']:
                        review_shots.run(objects=names,mode=mode,res=240,out=str(root/(mode+'.png')))
if __name__=='__main__': run()






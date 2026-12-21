"""Photo-derived connector meshes. Local XY mating plane; z=0 at first contact."""
from math import asin, pi, sin, cos
import bpy, bmesh
from mathutils import Vector
from mathutils.geometry import tessellate_polygon
import generate as g
import connector_catalog

def box(name,w,h,z,t,mat,x=0,y=0,r=0,b=.08):
    return make(name,g.transform(g.rect(w,h,r),x,y),z,t,mat,b)
def make(name,p,z,t,m,b=0):
    o=g.part(name,p,z,t,m)
    if b:g.bevel(o,b)
    return o

def cue(ob, label, points):
    """Sample a physical indexing feature on this solid in its mating frame."""
    if 'direction_features' not in ob:
        ob['direction_features'] = {}
    ob['direction_features'][label] = [float(c) for point in points for c in point]
    return ob

def disk(x,y,r,n=40):
    return g.transform(g.regular(n,r),x,y)
def bore(o,p,z,t):
    # Always cut before bevel.
    g.cut(o,g.part('Cutter',p,z,t,steel))

def _flat_prism(loops,z,t):
    """Original cap/side winding, retained for the historical catalogue."""
    tris=tessellate_polygon([[Vector((x,y)) for x,y in loop] for loop in loops])
    flat=[pt for loop in loops for pt in loop]
    n=len(flat)
    verts=[(x,y,z) for x,y in flat]+[(x,y,t) for x,y in flat]
    faces=[(i0,i2,i1) for i0,i1,i2 in tris]+[(n+i0,n+i1,n+i2) for i0,i1,i2 in tris]
    offset=0
    for loop_idx,loop in enumerate(loops):
        k=len(loop)
        area=sum(loop[i][0]*loop[(i+1)%k][1]-loop[(i+1)%k][0]*loop[i][1] for i in range(k))
        flip=(area>0)!=(loop_idx==0)
        for i in range(k):
            a,c=offset+i,offset+(i+1)%k
            faces.append((c,a,n+a,n+c) if flip else (a,c,n+c,n+a))
        offset+=k
    return verts,faces

def _lip_geometry(loops,z,t,radius):
    """Roll the two rims *before* tessellation, keeping both contact planes.

    Bevel after triangulation can flip thin cap triangles between adjacent
    holes. Each rim uses the same XY vertices as its cap and three rounded
    bands connecting it to the unchanged wall. The solid is on the left of
    each directed edge (outer loop CCW, holes CW).
    """
    points,offsets,edges,spans=[],[],[],[]
    for index,path in enumerate(loops):
        loop=[Vector(p) for p in path]
        area=sum(a.x*b.y-a.y*b.x for a,b in zip(loop,loop[1:]+loop[:1]))
        if (area>0)!=(index==0):loop.reverse()
        start=len(points)
        points.extend(loop)
        spans.append(slice(start,len(points)))
        normals=[]
        for j,p in enumerate(loop):
            k=(j+1)%len(loop)
            d=loop[k]-p
            normals.append(Vector((-d.y,d.x)).normalized())
            edges.append((start+j,start+k))
        for j,a in enumerate(normals):
            b=normals[j-1]
            offsets.append((a+b)/max(.001,1+a.dot(b)))

    radius=min(radius,(t-z)*.45)
    # Clamp narrow fillets before an edge reverses or two cutouts merge.
    n=len(points)
    for _ in range(10):
        cap=[p+radius*d for p,d in zip(points,offsets)]
        if all((cap[j]-cap[i]).dot(points[j]-points[i])>0 for i,j in edges):
            tris=tessellate_polygon([cap[s] for s in spans])
            if len(tris)==n+2*len(loops)-4:break
        radius*=.5
    else:
        raise ValueError('Cannot fit rounded rim to aperture')
    arc=((1.,0.),(.5,.134),(.134,.5),(0.,1.))
    sections=[(u,z+radius*v) for u,v in arc]+[(u,t-radius*v) for u,v in reversed(arc)]
    verts=[(p.x+u*(q.x-p.x),p.y+u*(q.y-p.y),height)
           for u,height in sections for p,q in zip(points,cap)]
    end=n*(len(sections)-1)
    faces=[(i,k,j) for i,j,k in tris]+[(end+i,end+j,end+k) for i,j,k in tris]
    faces.extend((a+i,c+i,c+i+n,a+i+n) for i in range(0,end,n) for a,c in edges)
    return verts,faces

def prism_with_holes(name,outer,holes,z,t,mat,b=0):
    loops=[outer,*holes]
    family=g.group.get('connector_family',g.group.name)
    if b and (family in connector_catalog.SPECS or name in ('Faceplate','LC rim')):
        verts,faces=_lip_geometry(loops,z,t,b)
        b=0
    else:
        verts,faces=_flat_prism(loops,z,t)
    mesh=bpy.data.meshes.new(name)
    mesh.from_pydata(verts,[],faces)
    bm=bmesh.new()
    bm.from_mesh(mesh)
    # A horizontal row of holes can give the scanline tessellator a triangle
    # with three collinear vertices. Flip only interior cap diagonals. Keep
    # every aperture boundary point.
    bm.normal_update()
    if any(f.normal.length_squared<.99 for f in bm.faces):
        caps=[f for f in bm.faces if len(f.verts)==3]
        edges=[e for e in bm.edges if all(len(f.verts)==3 for f in e.link_faces)]
        bmesh.ops.beautify_fill(bm,faces=caps,edges=edges)
    # Dissolve interior flat cap diagonals while preserving all outer/hole vertices.
    flat_edges=[e for e in bm.edges if e.is_manifold and abs(e.calc_face_angle(0.0))<1e-4]
    if flat_edges:
        bmesh.ops.dissolve_limit(bm,angle_limit=1e-4,use_dissolve_boundaries=False,verts=[],edges=flat_edges)
    bmesh.ops.recalc_face_normals(bm,faces=list(bm.faces))
    bm.to_mesh(mesh)
    bm.free()
    mesh.update()
    ob=bpy.data.objects.new(name,mesh)
    g.group.objects.link(ob)
    mesh.materials.append(mat)
    if b:g.bevel(ob,b)
    return ob

def ring(name,p,q,z,t,m,b=.04):
    return prism_with_holes(name,p,[q],z,t,m,b)
def init():
    global steel,brass,ivory,black,blue,white,red,grey
    global yellow,green,orange,cyan,coolwhite
    steel=g.mat('Nickel',(.59,.62,.66),.94,.2)
    brass=g.mat('Brass',(.81,.48,.135),.89,.22)
    ivory=g.mat('ABS',(.76,.72,.63),0,.34)
    white=g.mat('Porcelain',(.88,.86,.8),0,.22)
    black=g.mat('Nylon',(.012,.015,.021),0,.31)
    blue=g.mat('Ultramarine',(.018,.073,.38),0,.33)
    red=g.mat('Indicator',(.61,.025,.008),0,.27)
    grey=g.mat('Overmould',(.19,.21,.23),0,.48)
    yellow=g.mat('Battery nylon',(.99,.52,.012),0,.31)
    green=g.mat('Terminal polyamide',(.018,.34,.092),0,.35)
    orange=g.mat('Signal orange',(.94,.144,.009),0,.32)
    cyan=g.mat('Optical aqua',(.03,.54,.65),0,.36)
    coolwhite=g.mat('White PC/ABS',(.90,.925,.95),0,.32)
    import rich
    for i,m in enumerate([steel,brass,black,ivory,blue,grey]): rich.grain(m,g.R,i<2)
def screw(x,y,z,r):
    ang=g.R.random()*pi
    base_top=z+r*.055
    make('Slotted screw',disk(x,y,r,32),z,base_top,steel)
    a0=asin(min(.95,.11))
    n=12
    for offset in (0.0,pi):
        pts=[(r*cos(offset+a0+(pi-2*a0)*i/n),r*sin(offset+a0+(pi-2*a0)*i/n)) for i in range(n+1)]
        make('Slotted screw head',g.transform(pts,x,y,ang),base_top,z+r*.21,steel,.025)


def connector(kind, plug, style='plain'):
    """Dispatch the new families; both calls return the local port footprint."""
    # setup() creates a fresh collection for every assembly. Its name can be
    # a review label; the explicit family covers plug, socket and carrier.
    g.group['connector_family']=kind
    if kind == 'GB2099_CN':
        return cn_mains(kind, plug)
    if kind == 'PinKey':
        return connector_catalog.BUILDERS[kind](kind, plug, style)
    return connector_catalog.BUILDERS[kind](kind, plug)


# XY of the *centre slot* in each shared Type A/I group. Positive Y is up
# the strip, so the two splayed slots of each group are below the straight row.
CN_PORTS = tuple((x, y) for x in (-37., 0.) for y in (-26., 0., 26.))
CN_FACE = 1.32  # thickness of the rolled white aperture walls
CN_LIDS = {  # width, height, centre x/y, corner radius, switch x
    'cn_strip': (105, 93, -3, -5.6, 8.4, 31),
    'wall': (82, 82, 0, -5.6, 4.5, 28),
}


def cn_mains(kind, plug, site='cn_strip'):
    """GB two-blade plug and the shared three-slot face in the robot photo."""
    g.group['connector_family']=kind
    if plug:
        # 12.70 mm centres, not adjacent slots! No offset of either contact axis.
        nickel=g.mat('Stamped nickel',(.37,.39,.42),.89,.28)
        for x in (-6.35, 6.35):
            box('Nickel flat pin', 1.5, 6.4, 0, 16, nickel, x, r=.16, b=.24)
            box('Blade root', 2.6, 7.45, 15.55, 16, coolwhite, x, r=.64, b=.14)
        box('Welded nose', 31.8, 18.8, 16, 17.55, coolwhite, r=4.5, b=.54)
        box('Case joint', 31.5, 18.5, 17.55, 17.72, white, r=4.4, b=.05)
        box('Overmould', 32, 19, 17.72, 33.8, coolwhite, r=4.6, b=.94)
        box('Cable shoulder', 23, 14.5, 33.8, 35.2, coolwhite, r=5.2, b=.6)
        make('Cord flex', disk(0, 0, 4.25), 35.2, 44, coolwhite, .28)
        for i in range(5):
            z = 35.2 + i*1.68
            ring('Cord fin', disk(0, 0, 6.2-.34*i), disk(0, 0, 4.25),
                 z, z+1.16, coolwhite, .15)
    else:
        w,h,cx,cy,r,sx = CN_LIDS[site]
        perimeter = g.transform(g.rect(w,h,r),cx,cy)
        # One continuous flush lid. On the strip there are no seams, decals or
        # separate raised socket tiles between adjacent groups.
        ports = CN_PORTS if site=='cn_strip' else ((0,0),)
        straight = [(x,0,0) for x in (-6.35,0,6.35)]
        # The wider end of the V faces the three straight slots (+Y).
        sloped = [(s*6.9,-11.1,-s*pi/6) for s in (-1,1)]
        holes = [g.transform(g.rect(2.04,7.08,.18),x+u,y+v,a)
                 for x,y in ports for u,v,a in straight+sloped]
        switch = g.transform(g.rect(11.8,21,4.6),sx,0)
        prism_with_holes('Five-way unibody face',perimeter,holes+[switch],
                         -CN_FACE,0,coolwhite,.23)
        # Deep, dark guides and real spring edges, not black marks on the lid.
        for x,y in ports:
            guides = [g.transform(g.rect(2.04,7.08,.18),x+u,y+v,a)
                      for u,v,a in straight+sloped]
            prism_with_holes('Recessed shutter guides',g.transform(g.rect(26,22,2),x,y-5.5),
                             guides,-17.4,-CN_FACE,grey)
            box('Socket floor',26,22,-18,-17.4,black,x,y-5.5,2)
            for u in (-6.35,6.35):
                box('Spring clip',.15,4.9,-14.8,-6.3,brass,x+u+.945,y,b=.05)
    # Pose and camera scale are for ONE port, independent of the outlet count.
    return 32,26

def usb(kind,plug):
    c=kind=='USB-C'
    w,h,r,L=(8.3,2.5,1.21,6.5) if c else (12,4.5,.32,11.8)
    p=g.rect(w,h,r)
    if plug:
        shell=ring('Folded shield',p,g.rect(w-.48,h-.48,r-.23),0,L,steel,0)
        if not c:
            for x in (-2.95,2.95):
                # Window punches run transversely through both broad shield faces.
                tool=g.part('Punch',g.transform(g.rect(2.2,2.05,.14),x,4.5),-5,5,steel)
                tool.rotation_euler.x=pi/2
                g.cut(shell,tool)
            box('Insulator',11.54,1.76,.32,L,ivory,y=.9,b=.055)
            for x in [-3.5,-1,1,3.5]:box('Wiper',.83,.12,.84,L,brass,x,-.025,b=.022)
        else:
            ring('Contact carrier',g.rect(7.86,2.06,.99),g.rect(6.82,1.18,.57),.19,L,black)
            for i in range(12):
                for s in (-1,1):box('Wiper',.22,.08,.4,L,brass,(i-5.5)*.48,s*.565,b=.015)
        g.bevel(shell,.04)
        W,H=(11.6,5.7) if c else (15.7,7.6)
        box('Overmould',W,H,L,L+14,black if c else ivory,r=H*.38,b=.48)
        for j in range(3):
            make('Strain relief',disk(0,0,H*(.43-j*.032)),L+14+1.14*j,L+15.14+1.14*j,grey,.12)
        make('Cable',disk(0,0,H*.275),L+17.42,L+21,black if c else ivory,.04)
    else:
        ring('Receptacle lip',g.rect(w+2,h+2,r+.8),g.rect(w+.42,h+.42,r+.16),-4,0,steel,.08)
        box('Back',w+2,h+2,-5,-4,black,r=r+.8)
        y=0 if c else -1.04
        box('Tongue',6.45 if c else 10.95,.78 if c else 1.52,-4,-.53,black if c else ivory,y=y,r=.22)
        for i in range(12 if c else 4):
            x=(i-5.5)*.48 if c else [-3.5,-1,1,3.5][i]
            box('Spring contact',.23 if c else .86,.09,-4,-.74,brass,x,y+(.415 if c else .79),b=.02)
    return w+2,h+2

def dsub(kind,plug):
    vga=kind=='VGA'
    p=[(-7.1,-4.1),(7.1,-4.1),(8,-3.35),(9,2.9),(8.05,4.2),(-8.05,4.2),(-9,2.9),(-8,-3.35)]
    scale=lambda s:[(x*s,y*s) for x,y in p]
    pins=[((i-(n-1)/2)*(2.29 if vga else 2.75),y) for n,y in ([(5,2),(5,0),(5,-2)] if vga else [(5,1.38),(4,-1.38)]) for i in range(n)]
    z=5.6 if plug else -4.8
    box('Mount flange',30,12,z if plug else z-1,z+1 if plug else z,steel,r=1.5,b=.17)
    if plug:
        ring('D shell',p,scale(.925),0,z,steel,.085)
        make('Pin bed',scale(.935),z-1,z,black,.06)
        for x,y in pins:make('Contact',disk(x,y,.34,16),.38,z-.85,brass,.15)
        box('Hood',30.4,14,z+1,z+15,blue if vga else grey,r=2.5,b=.72)
    else:
        ring('Socket shell',scale(1.13),scale(1.045),z,0,steel,.08)
        prism_with_holes('Perforated insulator',scale(.89),[disk(x,y,.55,16) for x,y in pins],z,-.34,blue if vga else black,.072)
    for x in (-12.45,12.45):
        ring('Hex standoff',disk(x,0,2.45,6),disk(x,0,1.25,24),1.1 if plug else z,z if plug else -.18,steel,.085)
    return 31,14

def mains_face_size(kind,w,h):
    return (39,39) if kind=='Schuko' else (1.24*w,1.3*h)

def mains(kind,plug):
    uk=kind=='BS1363'
    au=kind=='AS3112'
    us=kind.startswith('NEMA')
    eu=kind=='Schuko'
    swiss=kind=='T12'
    if uk:
        pins=[(g.transform(g.rect(6.3,4),x,-7),8) for x in [-11,11]]+[(g.transform(g.rect(4,7.6),0,14),0)]
        W,H,L=47,47,23
    elif au:
        pins=[(g.transform(g.rect(1.6,6.3),x*6.85,4,-x*pi/6),2) for x in [-1,1]]+[(g.transform(g.rect(1.6,6.3),0,-7.7),0)]
        W,H,L=31,31,19
    elif us:
        earth=kind=='NEMA5'
        pins=[(g.transform(g.rect(1.52,6.25),x,3),2 if earth else 0) for x in [-6.35,6.35]]
        if earth:pins.append((disk(0,-8.7,2.35),0))
        W,H,L=28,29,18
    else:
        pins=[(disk(x,0,2.36 if eu else 2),0) for x in [-9.5,9.5]]
        if swiss:pins.append((disk(0,-5,2),0))
        W,H,L=(36,36,19) if eu else (34,16,19)
    skin=white if uk or eu else black
    if plug:
        for j,(p,start) in enumerate(pins):
            sleeve=(not us and not eu and j<2)
            make('Blade',p,start,L-7 if sleeve else L,brass if uk or us else steel,.27)
            if sleeve:make('Insulated base',p,L-7,L,black,.16)
        profile=disk(0,0,18,64) if eu else g.rect(W,H,min(W,H)*(.23 if uk else .32))
        make('Moulded cap',profile,L,L+H*.56,skin,1.05)
        make('Split line',profile,L+H*.56,L+H*.56+.45,grey,.08)
        make('Rear cover',profile,L+H*.56+.45,L+H*.74,skin,.85)
        if uk:
            for x,y in [(-15,12),(15,12),(0,-15)]:
                make('Fastener',disk(x,y,1.9),L-.16,L,steel,.05)
        if eu:
            for side in (-1,1):
                box('Ground strip',5,.65,L+.9,L+H*.55,brass,0,side*18,b=.22)
        for j in range(4):
            t=L+H*.74+j*1.65
            make('Cord grip',disk(0,0,5.9-.4*j),t,t+1.65,skin,.28)
    else:
        face=disk(0,0,19.5,64) if eu else g.rect(W*1.24,H*1.3,min(W,H)*.16)
        holes=[g.port(p,.34) for p,_ in pins]
        if us or au or eu:
            y=0 if eu else -H*.52
            r=2.1 if eu else 1.55
            holes.append(disk(0,y,r+.15))
            screw(0,y,-.54,r)
            make('Screw seat',disk(0,y,r+.1),-5,-.54,grey)
        if eu:
            for side in (-1,1):
                holes.append(g.transform(g.rect(5.25,2.25,.24),0,side*16))
                box('Earth clip',5,2,-5,0,steel,0,side*16,b=.15)
        prism_with_holes('Faceplate',face,holes,-5,0,ivory if us else white,.19)
        make('Shutter',face,-6,-5,black,.1)
    return W,H

def circular(kind,plug):
    xlr=kind=='XLR'
    power=kind=='CEE'
    rad=20 if power else 9.3
    pos=([(-4,1.8),(4,1.8),(0,-3.3)] if xlr else
         [(10*cos(pi/2+2*pi*k/5),10*sin(pi/2+2*pi*k/5)) for k in range(5)] if power else
         [(5.7*cos(pi*k/4),5.7*sin(pi*k/4)) for k in range(5)])
    r=2.5 if power else .94 if xlr else .73
    m=blue if power else steel
    if plug:
        L=rad*1.22
        ring('Guide barrel',disk(0,0,rad,64),disk(0,0,rad*.9,64),0,L,m,.17)
        make('Pin carrier',disk(0,0,rad*.907),L*.78,L,black,.11)
        for x,y in pos:make('Round pin',disk(x,y,r,20),.74,L*.84,brass if power else steel,r*.39)
        make('Ferrule',disk(0,0,rad*1.13),L,L+rad*1.55,m,.34)
        for k in range(3):
            z=L+rad*1.55+k*rad*.16
            make('Grip collar',disk(0,0,rad*(1.13 if k!=1 else 1.06)),z,z+rad*.16,black,.14)
        make('Boot',disk(0,0,rad*.75),L+rad*2.03,L+rad*2.75,black,.5)
        key=box('Index key',rad*.25,rad*.12,.6,L-.14,m,0,-rad,b=.1)
        cue(key, 'Barrel key', [(x,-1.06*rad,z) for x in (-.1*rad,.1*rad)
                               for z in (1,L*.45,L*.82)])
    else:
        # The -Y rib must enter the keyway, including on the five-pole CEE
        # whose pin circle alone would admit several rotations.
        bore, half = 1.028*rad, .16*rad
        start = -pi/2 + asin(half/bore)
        angles = [start + (pi-2*start)*i/64 for i in range(65)]
        entry = [(bore*cos(a),bore*sin(a)) for a in angles]
        entry.extend([(-half,-1.2*rad),(half,-1.2*rad)])
        # Recess the screw heads below the contact plane. At large offsets
        # the barrel can land on either corner of the panel.
        centers = (-1.22*rad, 1.22*rad)
        holes = [disk(q,q,.212*rad,32) for q in centers]
        panel=prism_with_holes('Panel mount',g.rect(rad*3.25,rad*3.25,rad*.38),
                               [entry,*holes],-3,0,m,.13)
        cue(panel, 'Barrel keyway', [(sign*x*rad,y*rad,0) for sign in (-1,1)
                                    for x,y in ((.19,-1.04),(.19,-1.16),(.13,-1.23))])
        prism_with_holes('Dielectric',disk(0,0,rad*.87),[disk(x,y,r+.29,24) for x,y in pos],-4,-.28,blue if xlr else white if power else black,.12)
        box('Back',rad*3.25,rad*3.25,-5,-4,black,r=rad*.38)
        ring('Spacer',disk(0,0,rad*1.26),disk(0,0,rad*1.1),-4,-3,black)
        for q,hole in zip(centers,holes):
            make('Screw seat',hole,-3,-.05*rad,m)
            screw(q,q,-.05*rad,.19*rad)
    return rad*3.25,rad*3.25

def video(kind,plug):
    hd=kind=='HDMI'
    p=g.profiles['HDMI'][0] if hd else [(-8,-2.35),(6,-2.35),(8,-.35),(8,2.35),(-8,2.35)]
    scale=lambda a,b:[(x*a,y*b) for x,y in p]
    w=16 if hd else 19
    if plug:
        ring('Shield',p,scale(.95,.86),0,10,steel,.07)
        ring('Contact carrier',scale(.955,.87),scale(.82,.44),.28,10,black)
        for i in range(10):
            for s in [-1,1]:box('Contact',.27,.12,.54,9.88,brass,(i-4.5)*.98,s*.98,b=.02)
        box('Hood',w,8.8,10,28,black if hd else ivory,r=1.7,b=.65)
        for j in range(5):box('Grip',w+.6,9.4,12+j*2,12.7+j*2,black if hd else grey,r=1.8,b=.18)
        make('Boot',disk(0,0,3.5),28,34,black,.46)
    else:
        ring('Bezel',g.rect(w+2,8,.96),scale(1.04,1.1),-5,0,steel,.11)
        box('Backing',w+2,8,-6,-5,black,r=.96)
        if hd:
            make('Contact tongue',scale(.76,.35),-5,-.6,black,.06)
        else:
            box('Contact tongue',10.8,1.5,-5,-.6,black,r=.24)
        for i in range(10):box('Wiper',.32,.11,-5,-.78,brass,(i-4.5)*.98,.77,b=.02)
    return w+2,9

def network(kind,plug):
    sfp=kind=='SFP'
    if sfp:
        if plug:
            box('PCB',11.7,1,0,6,g.mat('FR4',(.015,.18,.082)),b=.09)
            for i in range(10):
                for side in [-1,1]:box('Edge finger',.59,.06,.27,3.68,brass,i*.98-4.41,.52*side,b=.018)
            box('Transceiver shell',13.4,8.5,4,49,steel,r=.45,b=.22)
            box('ID label',11,.08,11,39,white,0,-4.28,.035,.018)
            for j in range(13):
                box('Barcode',.18 if j%3 else .32,.055,16,23,black,(j-6)*.65,-4.337,b=.012)
            box('Optical block',13.4,9.6,49,56,black,r=.68,b=.3)
            for x in [-3.4,3.4]:
                ring('LC rim',g.transform(g.rect(6.1,8,.6),x),g.transform(g.rect(4.9,6.8,.3),x),56,58,steel)
                box('Bail pivot',.53,1.5,56,60,steel,x*1.89,0,.35)
            box('Pull tab',13.4,2,60,62,blue,r=.8)
        else:
            import optical
            optical.cage(kind)
        return 16,11
    if plug:
        clear=g.mat('Polycarbonate',(.58,.67,.71),0,.22)
        clear.node_tree.nodes.get('Principled BSDF').inputs['Transmission Weight'].default_value=.63
        box('Modular plug',11.7,6.6,0,18,clear,r=.36,b=.21)
        for i in range(8):
            x=(i-3.5)*1.03
            box('Crimp blade',.54,.41,.32,5.9,brass,x,-3.22,b=.06)
            make('Conductor',disk(x,0,.43,16),5.9,18.5,[ivory,blue,grey,brass][i%4],.05)
        box('Latch foot',4,1.6,2,5,clear,0,3.95,.3)
        box('Latch',3.7,.82,4.7,16,clear,0,4.7,.26)
        box('Boot',13,9,17.9,25,blue,r=1.6,b=.44)
        for j in range(5):make('Flex rib',disk(0,0,4.55-j*.32),25+j,26+j,blue,.2)
    else:
        p=[(-6.2,-3.7),(6.2,-3.7),(6.2,3.7),(2.6,3.7),(2.6,5.7),(-2.6,5.7),(-2.6,3.7),(-6.2,3.7)]
        ring('Shield',g.rect(16,14,.45),p,-8,0,steel,.09)
        box('Jack bed',15.7,13.7,-9,-7.94,black,r=.45)
        for j in range(8):box('Spring',.42,.21,-7.94,-1.85,brass,(j-3.5)*1.03,-3.565,b=.08)
        for s in [-1,1]:box('Link indicator',2.25,1.28,-.16,0,blue if s<0 else brass,5.45*s,5.23,.18,.04)
    return 16,14

# Production geometry and grasp dimensions, shared with the mesh audits.
sources={
'SFP':('e4992b7c29 072754dc49',network,6.7,28),
'RJ45':('18fc8ef72b 5b309b1c96',network,6.5,18.5),
'USB-A':('5d8a693025 94754f66ff',usb,7.85,15),
'USB-C':('1d7f31a179 3598478e1f',usb,5.8,9),
'DE9':('5c2e201e68 fcfc0cbb68',dsub,15.2,10),
'VGA':('be3b4f0af7 fcfc0cbb68',dsub,15.2,10),
'HDMI':('ea9e2fdc32 b83182e7ed',video,8.3,14),
'DP':('2138111600 62410d9539',video,9.8,14),
'BS1363':('3a7809fcaa 7963aae39c',mains,23.5,29),
'NEMA5':('5c613236f8 19b35abd37',mains,14,22),
'NEMA1':('5344649954 5c613236f8',mains,14,22),
'AS3112':('c04fc6dedf 6ff0225a53',mains,15.5,23),
'Schuko':('acf16dd247 e39f8671c8',mains,18,22),
'T12':('b1167507fd 2dae261f05',mains,17,21),
'XLR':('f400a22645 e847a4ee37',circular,10.51,14),
'DIN5':('14a1d4c284 dae2cf9b2c',circular,10.51,14),
'CEE':('e08fd777b6 50de724e6f',circular,22.6,31)}
sources.update({k:(f'{s.ref} {s.ref}',connector,s.grip,s.grasp_z) for k,s in connector_catalog.SPECS.items()})
end={'USB-A':32.8,'USB-C':27.5,'VGA':20.6,'DE9':20.6,'RJ45':30,
     'DP':34,'HDMI':34,'DIN5':36.921,'XLR':36.921,'CEE':79.4,
     'BS1363':64.38,'Schuko':52.24,'AS3112':48.54,'T12':37.44,
     'NEMA5':46.06,'NEMA1':46.06,'SFP':None}
end.update({k:s.end for k,s in connector_catalog.SPECS.items()})

"""Real device carriers. All geometry is built relative to the socket face."""
import bpy, math
from math import pi,cos,sin
import models as m
import generate as g
import power_connectors
import optical
import pin_key
from connector_catalog import SPECS
from mathutils import Matrix,Vector

def cable(points,r,mat):
    cu=bpy.data.curves.new('Flexible lead','CURVE')
    cu.dimensions='3D'
    cu.resolution_u=18
    cu.bevel_depth=r
    cu.bevel_resolution=5
    cu.use_fill_caps=True
    s=cu.splines.new('BEZIER')
    s.bezier_points.add(len(points)-1)
    for p,v in zip(s.bezier_points,points):
        p.co=v
        p.handle_left_type=p.handle_right_type='AUTO'
    o=bpy.data.objects.new('Flexible lead',cu)
    g.group.objects.link(o)
    cu.materials.append(mat)


def plug_lead(kind,tail,z,width,grip):
    """Keep the cable straight between the pads up to their proximal ends."""
    clearance=z+110
    if kind=='QSFP28':
        if g.group.get('lc_attached',True):
            for side in (-1,1):
                x=side*optical.LC_SPACING/2
                cable([(x,-.62,91.26),(x,-.62,135),(x+7,-6,169),(x+44,-42,212)],
                      1.0,g.R.choice([m.yellow,m.coolwhite]))
        return
    if tail is None:return
    if kind in power_connectors.WIRE_KINDS:
        return power_connectors.wire_harness(kind,tail,clearance)
    bend=tail+.48*width
    bend=max(bend,clearance)
    r={'EV-Type2':6.4,'EV-GBT':6.4,'EV-J1772':5.9,'EV-CCS':9,'EV-CHAdeMO':9,
       'LC-Duplex':1.45,'SC-Fiber':1.48,'ST-Fiber':1.48,'MPO':1.53}.get(kind,min(3.25,grip*.23))
    color={'RJ45':m.blue,'GB2099_CN':m.coolwhite,'IEC_C13':m.ivory,'Lightning':m.coolwhite,
           'Mini-DP':m.coolwhite,'LC-Duplex':m.orange,'SC-Fiber':m.orange,
           'ST-Fiber':m.orange,'MPO':m.cyan}.get(kind,m.black)
    cable([(0,0,tail-.4),(0,0,bend-.25*width),(0,0,bend),(.28*width,.19*width,bend+.52*width),
           (1.24*width,.27*width,bend+1.42*width)],r,color)


def cn_strip(site, texture, style):
    """The lid and the six sets of through holes belong to the receptacle."""
    strip=site=='cn_strip'
    w,h,x,y,r,sx=m.CN_LIDS[site]
    ports=m.CN_PORTS if strip else ((0,0),)
    voids=[g.transform(g.rect(26.2,22.2,1.96),u,v-5.5) for u,v in ports]
    voids.append(g.transform(g.rect(11.8,21,4.6),sx,0))
    lower=g.transform(g.rect(w,h,r),x,y)
    m.prism_with_holes('Lower PC moulding',lower,voids,-18,-m.CN_FACE,m.coolwhite,.12)
    seam=m.grey if style=='gasket' else m.white
    m.box('Housing seal',w-.3,h-.3,-18.42,-18,seam,x,y,r,.1)
    m.box('Lower cover',w,h,-26,-18.42,m.coolwhite,x,y,r,1.34)
    m.box('Switch recess',11.7,20.9,-18,-1.75,m.grey,sx,0,4.58,.06)
    m.box('Rocker switch',11.18,20.35,-1.75,-.16,m.coolwhite,sx,0,4.3,.57)
    # Low-contrast moulded power symbol and a small lens, below z=0.
    ink=g.mat('Laser etched PC',(.58,.62,.65),0,.46)
    arc=[(sx+rad*sin(a),rad*cos(a)) for rad,indices in
         ((2.65,range(33)),(2.2,range(32,-1,-1)))
         for i in indices for a in (.43+i*(2*pi-.86)/32,)]
    m.make('Power symbol',arc[::-1],-.16,-.11,ink)
    m.box('Power stroke',.48,2.94,-.16,-.11,ink,sx,1.73,.2,.01)
    m.box('Switch lens',3.4,.8,-.16,-.09,m.amber,sx,6,.35,.015)
    if strip:
        cable([(x+w/2-.2,0,-12),(x+w/2+15,0,-12),(101,9,-22),(165,-36,-22),(460,-58,-22)],
              3.65,m.coolwhite)
        m.box('Cable gland',11,10,-17,-7,m.coolwhite,x+w/2+5.5,0,2.2,.86)
        for j in range(3):
            m.box('Grip fin',1.12,10.8,-17.4,-6.6,m.coolwhite,
                  x+w/2+1.7+j*3.05,0,.46,.23)
        m.box('Workbench',900,900,-49,-26,texture,b=0)
    else:
        m.ring('86 mm surround',g.transform(g.rect(86,86,5),x,y),
               g.transform(g.rect(w+.4,h+.4,r),x,y),-26,-.72,m.white,.49)
        m.box('Plastered wall',920,920,-54,-26,texture,b=0)

def aux(x,y,w,h,z,kind):
    if kind=='jack':
        m.ring('Audio jack',m.disk(x,y,4),m.disk(x,y,1.92),z,0,w,.12)
        m.ring('Jack liner',m.disk(x,y,1.95),m.disk(x,y,1.66),z,-.1,m.black)
    elif kind=='usb':
        m.ring('USB frame',g.transform(g.rect(14,6,.6),x,y),g.transform(g.rect(12.7,5,.33),x,y),z,0,m.steel)
        m.box('Blue insert',11.8,1.75,z,-.22,m.blue,x,y+.98,.28)
    else:
        m.ring('Network bezel',g.transform(g.rect(16,14,.6),x,y),g.transform(g.rect(13,11,.35),x,y),z,0,m.steel)
        for i in range(8):m.box('RJ contact',.42,.6,z,-.77,m.brass,x+i-3.5,y-4,b=.045)
        for s in [-1,1]:m.box('LED',1.94,.89,-.15,0,m.green if s<0 else m.amber,x+s*5.2,y+6.19,.16,b=.035)

def hub_ports(width):
    return [(k*(max(14,width)+6),0) for k in (-2,-1,1,2)]

def neighbor_ports(kind,site,width):
    """All physical neighbors, including non-matching PC and hub sockets."""
    if site=='optical_switch' or (site=='switch' and kind=='SFP'):
        return dict.fromkeys(optical.ports(kind),kind)
    if site=='cn_strip':
        return {p:kind for p in m.CN_PORTS if any(p)}
    if site=='usb_hub':
        return dict.fromkeys(hub_ports(width),kind if kind in ('USB-A','USB-C') else 'USB-A')
    if site=='strip':
        return {(x,0):kind for x in (-87,-43.5,43.5,87)}
    if site=='switch':
        return {(x*18,y*17):'RJ45' for x in range(-6,7) for y in (0,1) if x or y}
    if site=='pc':
        ports={(x,-3):'USB-A' for x in (-49,-28,28,49)}
        ports.update({(x,12):'RJ45' if abs(x)>35 else 'USB-A' for x in (-49,-28,28,49)})
        ports.update({((i-2.5)*14,-20):'Audio' for i in range(6)})
        ports[(0,23)]='HDMI'
        return ports
    if site=='rack':
        return {(x,y):'XLR' for x in (-103,-63,63,103) for y in (-18,18)}
    return {}

def other_ports(kind,site,width):
    return [xy for xy,port in neighbor_ports(kind,site,width).items() if port==kind]

def cutout(w,h,style,round_port=False):
    grow=3.36 if style=='gasket' else .34
    if round_port:return m.disk(0,0,(max(w,h)+grow)/2,64)
    return g.rect(w+grow,h+grow,1.46 if style=='gasket' else .36)

def bulkhead(kind,w,h):
    """Fill the step between the fixing hardware and the equipment face."""
    r=w/2
    if kind in ('M8','M12'):
        bore,seat=(5.35,-6.28) if kind=='M8' else (7.35,-8.28)
        m.ring('Mounting shoulder',m.disk(0,0,r,64),m.disk(0,0,bore,64),
               seat,-1.34,m.steel,.15)
    elif kind=='GX16':
        # Clear the sliding collar as well as the 16 mm thread.
        m.ring('Socket flange',m.disk(0,0,r,64),m.disk(0,0,8.14,64),-9,-7.18,m.steel,.14)
        m.ring('Dust lip',m.disk(0,0,r,64),m.disk(0,0,10.68,64),-7.18,-1.24,m.black,.11)
    elif kind=='MIL5015':
        holes=[m.disk(0,0,22.42,80)]+[m.disk(x,y,2.72,24)
               for x in (-18.4,18.4) for y in (-18.4,18.4)]
        m.prism_with_holes('Flange spacer',g.rect(w,h,3.4),holes,-14.5,-2.1,m.grey,.16)

def bezel(w,h,z,coal):
    m.ring('Sealing bezel',g.rect(w+3,h+3,1.45),g.rect(w+.22,h+.22,.25),z,-.82,coal,.14)
    m.ring('Seal stripe',g.rect(w+2.35,h+2.35,1),g.rect(w+1.35,h+1.35,.6),-.82,-.6,m.blue,.06)

def usb_hub(kind,w,h,z,style,texture,coal):
    """Black five-port hub, including a single upstream jack for B cables."""
    ports=hub_ports(w)
    case_w=2*ports[-1][0]+31
    case_h=max(h+15,24)
    panel=g.rect(case_w,case_h,4)
    holes=[cutout(w,h,style)]
    downstream=kind if kind in ('USB-A','USB-C') else 'USB-A'
    # Matching downstream ports share the same finish. No colour cue for
    # the training label; the closest port must be inferred geometrically.
    surround=style if kind==downstream else 'plain'
    for x,y in ports:
        before=set(g.group.objects)
        a,b=m.usb(downstream,False)
        if surround=='gasket':bezel(a,b,z,coal)
        for ob in set(g.group.objects)-before:
            ob.data.transform(Matrix.Translation((x,y,0)))
        holes.append(g.transform(cutout(a,b,surround),x,y))
    m.prism_with_holes('Extruded hub',panel,holes,z,-.64,coal,.16)
    m.box('Hub base',case_w,case_h,z-8,z,m.black,r=4,b=.68)
    for x,y in [(0,0),*ports]:
        m.make('Port light',m.disk(x,case_h/2-3,.65),-.64,-.47,m.cyan,.06)
        m.box('Port index',3.6,.28,-.64,-.58,m.grey,x,-case_h/2+2.6,.1,.02)
    m.box('End cap',1.8,case_h-1,z-7,-1.3,m.black,-case_w/2-.9,0,.75,.4)
    cable([(-case_w/2-1,0,z-2),(-case_w/2-16,0,z-2),(-142,25,z-6),(-320,12,z-6)],
          1.98,m.black)
    m.box('Desk',800,840,z-21,z-8,texture,b=0)

def handheld(w,h,z,style,texture,light):
    """Bottom edge of a tablet / portable player with paired speaker grilles."""
    height=max(h+(5.1 if style=='gasket' else 3.9),8.6)
    holes=[cutout(w,h,style)]
    for s in (-1,1):
        for j in range(7):
            holes.append(m.disk(s*(15+2.16*j),0,.67,20))
        m.screw(s*(w/2+3.5),0,-.92,.78)
    m.prism_with_holes('Anodized edge',g.rect(75,height,height*.46),holes,z,-.92,light,.11)
    m.box('Device frame',75,height,z-134,z,m.black,r=height*.46,b=.63)
    m.box('Cover glass',69,.62,z-130,z-1,m.black,0,height/2,.26,.23)
    m.box('Table',680,650,z-158,z-134,texture,b=0)

def din_panel(w,h,z,style,coal,light,round_port):
    """Flanged instrument enclosure on a slotted 35 mm rail."""
    a,b=max(113,w+62),max(70,h+26)
    m.ring('Control panel',g.rect(a,b,3),cutout(w,h,style,round_port),z,-1,light,0)
    m.box('Controller',a,b,z-52,z,coal,r=3,b=1.18)
    for s in (-1,1):
        for t in (-1,1):m.screw(s*(a/2-6),t*(b/2-6),-1,2.26)
        m.box('Rail return',302,3,z-57,z-52,light,0,s*16,1,.41)
    for i in range(7):
        m.box('Cooling slit',1.7,13,-1,-.93,coal,-a/2+8+i*2.53,0,.78,.025)
    x=a/2-14
    m.box('PLC legend',12,35,-1,-.88,coal,x,0,1,.05)
    for i in range(4):
        y=9-6*i
        m.make('Diagnostic light',m.disk(x-2.8,y,1),-.88,-.56,
               (m.green,m.amber,m.green,m.black)[i],.12)
        m.box('Ink',4,.65,-.88,-.82,m.white,x+2,y,.29,.01)
    m.box('DIN latch',14,4,z-39,z-16,m.orange,0,-b/2-2,.85,.34)
    holes=[g.transform(g.rect(15,6,2.9),22*i) for i in range(-6,7)]
    m.prism_with_holes('DIN rail',g.rect(302,35,1),holes,z-58,z-57,light,.17)
    m.box('Switch cabinet',640,720,z-63,z-58,coal,b=0)

def audio_panel(w,h,z,style,coal,light,round_port):
    """Brushed faceplate with gain control, index marks and a level meter."""
    a,b=max(170,w+105),max(54,h+16)
    m.ring('Audio fascia',g.rect(a,b,3.4),cutout(w,h,style,round_port),z,-2.1,coal,.12)
    m.box('Mixer',a,b,z-95,z,m.black,r=3.4,b=1)
    x=w/2+23
    m.make('Gain knob',m.disk(x,0,11,64),-2.1,-.55,light,.48)
    m.box('Pointer',.8,4,-.55,-.43,m.black,x,7.8,.24,.05)
    for k in range(-10,11):
        a=k*pi/13
        p=g.transform(g.rect(.4,2.7 if k%5==0 else 1.55),x+14*sin(a),14*cos(a),-a)
        m.make('Gain scale',p,-2.1,-2.04,m.white)
    for k in range(10):
        m.box('Level LED',4.4,1.6,-2.1,-1.72,m.green if k<7 else m.amber if k<9 else m.red,
              -w/2-13,2.46*k-11,.39,.09)
    for s in (-1,1):m.screw(s*66,0,-2.1,2.32)

def pcb(w,h,z,style,texture):
    """Board mounted header with solder mask, traces, vias and passives."""
    mask=g.mat('Solder mask',(.014,.136,.069),.06,.31)
    trace=g.mat('Masked copper',(.022,.21,.1),.33,.34)
    m.box('FR4',138,106,z-1.6,z,mask,r=2,b=.12)
    m.box('Chassis tray',510,460,z-12,z-1.6,texture,b=0)
    for s in (-1,1):
        for t in (-1,1):m.screw(s*63,t*46,z,2.3)
        x=s*(w/2+9)
        for j in range(5):
            y=2.4*j-4.8
            m.box('SMD resistor',2.4,1.26,z,z+.84,m.black,x,y,.17,.075)
            for k in (-1,1):m.box('Solder',.43,1.32,z,z+.86,m.steel,x+k*1.41,y,.11,.044)
        for j in range(12):
            x=(j-5.5)*1.34
            y=h/2+8+(j%3)*3
            start=h/2+(1.57 if style=='gasket' else .07)
            m.box('Trace',.29,y-start,z,z+.031,trace,x,s*(start+y)/2,b=0)
            m.ring('Via',m.disk(x,s*y,.41,16),m.disk(x,s*y,.19,16),z+.031,z+.079,m.brass,0)
    m.box('IC package',16,10,z,z+1.9,m.black,0,35,.43,.17)
    for x in [-6.9+1.25*j for j in range(12)]:
        for s in (-1,1):m.box('Gull wing',.51,1.52,z,z+.58,m.steel,x,35+5.76*s,b=.1)

def _vehicle_opening(w,h,r,z,style):
    """Follow the rear mounting flange, including the radii at its corners."""
    def outline(d):
        return g.rect(w+2*d,h+2*d,r+d)
    if style=='plain':
        return outline(.24)
    m.ring('EPDM mounting seal',outline(2.44),outline(.24),z,-1.6,m.black,.32)
    m.ring('Compression bead',outline(1.93),outline(.76),-1.6,-1.04,m.grey,.21)
    return outline(2.64)

def dash(w,h,z,style,texture):
    """Recessed service bracket in the lower dash, above the bonnet release."""
    trim=g.mat('Graphite dash',(.064,.062,.06),0,.63)
    bracket=g.mat('Moulded support',(.53,.51,.47),0,.43)
    vent_y,pull_y=h/2+31,-h/2-28
    vent=g.transform(g.rect(131,28,6),0,vent_y)
    pull=g.transform(g.rect(46,18,3),0,pull_y)
    bezel=g.rect(w+28,h+20,6)
    m.box('Footwell',620,510,z-97,z-77,texture,b=0)
    m.box('Lower bolster',246,148,z-77,z,m.black,r=19,b=3)
    m.prism_with_holes('Dash trim',g.rect(246,148,19),[vent,bezel,pull],z,-5,trim,.91)
    clip_x=w/2+6.7
    slots=[g.transform(g.rect(5.5,14,1),s*clip_x) for s in (-1,1)]
    m.prism_with_holes('Service bracket',g.rect(w+27,h+19,5.5),
                       [_vehicle_opening(w,h,2,z,style),*slots],z,-3.3,bracket,.45)
    for s in (-1,1):
        x=s*clip_x
        m.box('Snap leg',4.7,12,z,-2.7,m.black,x,0,.7,.21)
        m.box('Snap hook',6.2,9,-2.7,-1.22,m.black,x-s*.48,0,.86,.4)
        for y in (-2,0,2):
            m.box('Latch rib',3.4,.68,-1.22,-.87,m.grey,x,y,.26,.13)
    # Two louvre banks at different depths inside a real opening.
    m.ring('Vent surround',g.transform(g.rect(130,27,5.5),0,vent_y),
           g.transform(g.rect(123,21,3.7),0,vent_y),z,-4.4,m.black,.54)
    for i in range(-4,5):
        m.box('Vent guide',1.6,20,z,-10,m.black,13*i,vent_y,.35,.23)
    for i in range(-2,3):
        m.box('Louvre',120,1.53,-10,-5.24,trim,0,vent_y+4*i,.58,.57)
    m.box('Air control',23,5.8,-5.24,-1.66,m.black,-23,vent_y,1.8,.67)
    m.box('Thumb trim',19,1.86,-1.66,-1.33,m.steel,-23,vent_y,.65,.13)
    m.ring('Release recess',g.transform(g.rect(45,17,2.7),0,pull_y),
           g.transform(g.rect(40,13,1.9),0,pull_y),z,-5.7,bracket,.54)
    m.box('Release stem',9,6,z,-6.2,m.black,0,pull_y+3,.84,.37)
    m.box('Bonnet pull',31,6,-6.2,-2.7,m.black,0,pull_y+3,1.7,.98)

def _ev_lid(kind,w,h,side):
    """Fully open door: reflect its centre across the vertical hinge pin."""
    colour=m.orange if kind=='EV-J1772' else m.black
    axis=w/2+11.6
    x=2*side*axis
    a,b=w-8,h-8
    def lid(inset):
        return g.transform(g.rect(a-2*inset,b-2*inset,a/2-6.7-inset),x)
    m.make('Open dust cover',lid(0),-12.4,-7.3,colour,1.4)
    m.ring('Cover rim',lid(0),lid(3.2),-7.3,-1.6,colour,.58)
    m.ring('Cover seal',lid(4.3),lid(8.6),-7.3,-2.34,m.grey,.94)
    tab=x+side*(a/2+4)
    m.box('Opening tab',8,12,-11.4,-3.4,colour,tab,0,1.6,.78)
    for y in (-3,0,3):
        m.box('Thumb ridge',5,1.22,-3.4,-2.5,colour,tab,y,.48,.35)

    # Extrude the knuckles along Y. Bake this transform into each mesh:
    # devices.place replaces the complete object matrix for every new pose.
    hinge=Matrix.Translation((side*axis,0,-4.1)) @ Matrix.Rotation(pi/2,4,'X')
    if side<0:
        hinge @= Matrix.Rotation(pi,4,'Y')
    pin=m.disk(0,0,1.5,24)
    eye=m.disk(0,0,1.61,24)
    barrel=m.disk(0,0,3.3,32)
    foot=barrel[:17]+[(-3.3,-3.7),(3.3,-3.7)]
    reach=axis-a/2
    arm=barrel[4:29]+[(reach,barrel[28][1]),(reach,barrel[4][1])]
    m.make('Door axle',pin,-16,16,m.steel,.23).data.transform(hinge)
    m.ring('Hinge arm',arm,eye,-6,6,colour,.28).data.transform(hinge)
    for y in (-11,11):
        m.ring('Hinge foot',foot,eye,y-4.6,y+4.6,m.black,.3).data.transform(hinge)

def ev_post(kind,w,h,z,style,texture,coal,light):
    """Single charging point with a hinged dust cap and status light guide."""
    side=-1 if kind=='EV-CHAdeMO' else 1
    shell=g.mat('Enamelled steel',(.7,.73,.75),.23,.31)
    m.box('Charging bay',1600,1900,z-405,z-375,texture,b=0)
    m.box('Pedestal',186,800,z-132,z-12,coal,0,-602,12,2.3)
    m.box('Station housing',356,356,z-152,z,coal,0,-24,27,5.3)
    status_y=h/2+44
    windows=[g.rect(w+53,h+44,19),g.transform(g.rect(108,21,10),0,status_y)]
    m.prism_with_holes('Charging station',g.transform(g.rect(354,354,26),0,-24),
                       windows,z,-14.4,shell,1.8)
    m.ring('Inlet frame',g.rect(w+52,h+43,18.5),g.rect(w+43,h+34,14),
           z,-12.1,light,1.1)
    m.ring('Door seat',g.rect(w+42,h+33,13.5),_vehicle_opening(w,h,8,z,style),
           z,-7.8,coal,.96)
    _ev_lid(kind,w,h,side)
    catch=-side*(w/2+11.6)
    m.ring('Lid catch',g.transform(g.rect(11.6,25,3),catch),
           g.transform(g.rect(6.8,14,1.8),catch),-7.8,-2.2,m.black,.64)
    m.box('Latch bar',9.6,2.4,-2.2,-1.12,m.steel,catch,0,.55,.42)
    lens=g.mat('Ready light',(.01,.58,.33),0,.22)
    shader=lens.node_tree.nodes.get('Principled BSDF')
    shader.inputs['Emission Color'].default_value=(.01,.86,.42,1)
    shader.inputs['Emission Strength'].default_value=1.6
    m.box('Status window',107,20,z,-13.6,m.black,0,status_y,9.5,.92)
    bolt=[(-3,-7),(-1,-1),(-5,-1),(.6,7),(4,7),(1,1),(5,1)]
    m.make('Charging symbol',g.transform(bolt[::-1],-40,status_y),-13.6,-13.47,m.coolwhite)
    for i in range(4):
        m.box('Status segment',16,4,-13.6,-12.9,lens,-22+20*i,status_y,1.86,.32)
    for s in (-1,1):
        m.box('Side rail',9,286,z-135,z-5,light,s*182.5,-24,4,2.1)
        for y in (-169,121):
            m.screw(s*145,y,-14.4,4.3)

def build(kind,site,W,H,texture,style="plain",base_z=None):
    m.amber=g.mat('Amber',(.95,.45,.017))
    if kind=='GB2099_CN':return cn_strip(site,texture,style)
    if kind=='PinKey':return pin_key.mount(site,style)
    coal=g.mat('Powder coat',(.037,.043,.057),.36,.41)
    light=g.mat('Anodized',(.46,.49,.55),.72,.31)
    if site=='optical_switch' or (site=='switch' and kind=='SFP'):
        return optical.switch(kind,style,coal)
    z=-50 if kind=="SFP" else -9 if kind=="RJ45" else -5.8 if kind in ['DE9','VGA'] else -6 if kind in ['HDMI','DP','BS1363','NEMA5','NEMA1','AS3112','T12','Schuko'] else -5
    if kind in SPECS and base_z is not None:z=base_z
    if site in ('dash','ev_post') and base_z is None:
        # Direct preview builds can omit the depth supplied by devices.prepare.
        z=min((v.co.z for o in g.group.objects if o.type=='MESH'
               for v in o.data.vertices if v.co.z<0),default=-40)
    if site=='dash':return dash(W,H,z,style,texture)
    if site=='ev_post':return ev_post(kind,W,H,z,style,texture,coal,light)
    round_port=kind in ('M8','M12','GX16')
    bulkhead(kind,W,H)
    if style=='gasket' and round_port:
        r=max(W,H)/2
        m.ring('Sealing bezel',m.disk(0,0,r+1.5,64),m.disk(0,0,r+.11,64),z,-.82,coal,.14)
        m.ring('Seal stripe',m.disk(0,0,r+1.175,64),m.disk(0,0,r+.675,64),-.82,-.6,m.blue,.06)
    elif style=='gasket':
        # Keep the surround behind the mating face; clear the socket's full footprint.
        w,h=m.mains_face_size(kind,W,H) if m.sources[kind][1] is m.mains else (W,H)
        bezel(w,h,z,coal)
    if site=='usb_hub':return usb_hub(kind,W,H,z,style,texture,coal)
    if site=='handheld':return handheld(W,H,z,style,texture,light)
    if site=='din_panel':return din_panel(W,H,z,style,coal,light,round_port)
    if site=='audio_panel':return audio_panel(W,H,z,style,coal,light,round_port)
    if site=='pcb':return pcb(W,H,z,style,texture)
    if site=='extension' and kind in power_connectors.WIRE_KINDS:
        # The second half of a crimp harness is not a mains extension socket.
        cover={'XT60':m.yellow,'Deans_T':m.red,'Molex4':m.ivory}.get(kind,m.black)
        m.box('Terminal cover',W,H,z-5,z,cover,r=.88,b=.27)
        before=set(g.group.objects)
        power_connectors.wire_harness(kind,5-z,115-z)
        for ob in set(g.group.objects)-before:
            ob.data.transform(Matrix.Diagonal((1,1,-1,1)))
            if ob.type=='MESH':ob.data.flip_normals()
        m.box('Bench',900,900,z-220,z-207,texture,b=0)
        return
    if site in ['extension','coupler']:
        # Independent moulded inline socket terminating in a flexible cord.
        radial=site=='coupler'
        A,B=W*1.34,H*1.41
        mat=m.blue if radial else m.black if kind.startswith('NEMA') or round_port else m.ivory
        profile=m.disk(0,0,W*.74,64) if radial else g.rect(A,B,min(A,B)*.28)
        if round_port:profile=m.disk(0,0,W*.5+1.5,64)
        m.make('Outer sleeve',profile,z-W*.78,z,mat,.62)
        for j in range(4):
            top=z-W*(.78+.105*j)
            f=1.035 if j%2==0 else .965
            m.make('Moulded rib',[(x*f,y*f) for x,y in profile],top-.105*W,top,mat if j!=1 else coal,.28)
        for j in range(6):
            top=z-W*(1.2+.072*j)
            m.make('Strain relief',m.disk(0,0,W*(.36-.036*j)),top-.072*W,top,mat,.18)
        end=z-1.632*W
        cable([(0,0,end+.12),(0,0,end-.4*W),(.6*W,-.32*W,end-1.35*W),(2.3*W,-.65*W,end-1.55*W),(3.8*W,.2*W,end-2*W)],.126*W,m.black)
        if radial:
            m.make('Hinge',m.disk(0,W*.74,W*.14),z-W*.5,z-.45,light,.42)
            m.make('Open lid',m.disk(0,W*1.47,W*.7,64),z-4,z-1,mat,.46)
            m.ring('Lid gasket',m.disk(0,W*1.47,W*.58),m.disk(0,W*1.47,W*.5),z-1,z+.2,m.black)
        m.box('Background',900,900,end-4*W-7,end-4*W,texture,b=0)
        cable([(-4*W,-W,end-2*W),(-1.5*W,.5*W,end-2.3*W),(-1*W,2*W,end-2*W),(W,3*W,end-2*W)],.085*W,m.grey)
    elif site=='wall':
        m.box('Wall',1200,1200,z-37,z-14,g.mat('Plaster',(.45,.48,.44),0,.85),b=0)
        m.box('Switch box',91,93,z-14,z-3,m.ivory,r=6,b=1.65)
        if kind in SPECS:
            m.ring('Flush faceplate',g.rect(86,88,5),cutout(W,H,style),z-3,-3.7,m.white,.47)
            m.box('Outlet support',W,H,z-3,z,m.white,r=1,b=.25)
            z=-3.7
        else:m.box('Decorative frame',86,88,z-3,z,m.white,r=5,b=1.1)
        if kind=='Schuko':
            m.ring('Recess wall',m.disk(0,0,24),m.disk(0,0,19.7),z,5,m.white,.58)
        else:
            rocker_x=38 if kind=='BS1363' else 35
            m.box('Rocker',12,25,z,z+3,m.white,rocker_x,5,2,.88)
            m.box('Switch stripe',7,1.8,z+3,z+3.16,m.red,rocker_x,12,.4,.06)
        for side in [-1,1]:m.screw(34*side,-30,z,2.2)
    elif site=='strip':
        m.box('Power strip body',235,55,z-27,z,m.black,r=8,b=2.3)
        for x,y in neighbor_ports(kind,site,W):
            start=len(g.group.objects)
            m.mains(kind,False)
            for ob in list(g.group.objects)[start:]:
                ob.data.transform(Matrix.Translation((x,y,0)))
        cable([(110,0,z-12),(145,0,z-12),(200,55,z-16)],4,m.black)
        m.box('Bench',700,700,z-40,z-27,texture,b=0)
    elif site=='switch':
        m.box('Switch chassis',310,52,-125,-10,coal,r=3,b=1)
        m.box('Front extrusion',310,51,-10,-9,coal,r=2)
        for x,y in neighbor_ports(kind,site,W):
            start=len(g.group.objects)
            m.network('RJ45',False)
            for ob in list(g.group.objects)[start:]:
                ob.data.transform(Matrix.Translation((x,y,0)))
        for i in range(-6,7):
            m.box('Index stripe',.42,4,-9,-8.86,m.white,i*18,-13,b=.035)
        m.box('Rack shelf',360,7,-140,0,m.black,0,-29,1,.3)
    elif site=='rack':
        m.box('Rack chassis',350,90,z-94,z-2,coal,r=3,b=1.4)
        if kind in SPECS or kind=='SFP':
            m.box('Backer',350,89,z-2,z,coal,r=2.6)
            m.ring('Brushed front',g.rect(350,89,2.6),cutout(W,H,style),z,-2.5,coal,0)
            z=-2.5
        else:m.box('Brushed front',350,89,z-2,z,light if kind=='DIN5' else coal,r=2.6,b=.6)
        for x in (-103,-63,63,103):
            for y in [-18,18]:
                m.ring('Channel flange',g.transform(g.rect(30,30,3),x,y),m.disk(x,y,10),z,0,coal)
                m.make('Input',m.disk(x,y,8.8),z,-.6,m.black,.22)
                for i in range(3):
                    a=2*pi*i/3
                    m.make('Input contact',m.disk(x+4*cos(a),y+4*sin(a),1.15),-.6,-.1,m.brass)
        for s in [-1,1]:
            m.screw(s*max(22,W/2+4),0,z,2)
            for i in range(6):m.box('Channel meter',2.5,1.6,z,z+.45,m.green if i<4 else m.amber,s*max(30,W/2+10),3*i-7,.32)
        m.box('Rack below',350,50,z-90,z-4,m.black,0,-69.9,2,.7)
    else:
        # PC rear I/O shield: folded perimeter, staggered ports, adjacent ventilated enclosure.
        m.box('Case',198,198,z-115,z-5,coal,13,0,3,1.8)
        if kind in SPECS or kind=='SFP':
            m.box('Case liner',122,66,z-5,z,coal,r=1.1)
            m.ring('I/O shield',g.rect(122,66,1.1),cutout(W,H,style),z,-2.42,light,0)
            z=-2.42
        else:m.box('I/O shield',122,66,z-5,z,light,0,0,1.1,.34)
        for y in [-34,34]:m.box('Folded lip',128,2,z-5,z+1,coal,0,y,.64,.3)
        for x in [-63,63]:m.box('Shield rim',3,66,z-5,z+.5,coal,x,0,.52,.24)
        for (x,y),port in neighbor_ports(kind,site,W).items():
            if port=='Audio':
                color=[m.blue,m.green,m.red,m.black,m.amber,m.grey][int(x/14+2.5)]
                aux(x,y,color,0,z,'jack')
            elif port=='HDMI':
                m.ring('HDMI frame',g.transform(g.rect(17,7,.6),x,y),
                       g.transform(g.profiles['HDMI'][0],x,y),z,0,m.steel)
                m.box('Video tongue',10,1.2,z,-.4,m.grey,x,y)
            else:
                aux(x,y,0,0,z,'net' if port=='RJ45' else 'usb')
        for i in range(9):
            for j in range(4):
                m.ring('Honeycomb',m.disk(72+8.2*j+(i%2)*4.1,7.1*i-27,3.99,6),
                       m.disk(72+8.2*j+(i%2)*4.1,7.1*i-27,3.65,6),z-5,z-3.9,light)
        for y in [-53,-77]:
            m.box('Expansion slot',134,18,z-5,z-2,light,6,y,1,.32)
            for j in range(13):m.box('Vent',5,11,z-2,z-1.92,coal,j*8-45,y,1.7,.025)
        for x in [-54,54]:m.screw(x,26,z,2.35)






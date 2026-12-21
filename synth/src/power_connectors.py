"""Cord-end appliance couplers and crimp housings (mm).

Plug here means the gripped cable end, which has *female* contacts for
IEC 60320 and many wire harnesses. A single XY section drives both halves.
The moving nose starts at zero and the appliance pins stay inside the well.
"""
from math import cos, pi, sin

from connector_spec import Spec


SPECS = {
    'IEC_C13': Spec('IEC_C13_C14', 14, 18, 47, 'pc rack din_panel', thickness=19),
    # Nonpolarised (two round lobes); 180 degrees gives the same mating pose.
    'IEC_C7': Spec('IEC_C7_C8', 9.5, 13, 35, 'rack audio_panel', thickness=10, symmetry=2),
    'IEC_C5': Spec('IEC_C5_C6', 10.5, 14, 38, 'rack extension', thickness=15),
    'IEC_C19': Spec('IEC_C19_C20', 16.5, 20, 51, 'rack din_panel', thickness=24),
    'XT60': Spec('XT60', 7.9, 9.4, 20.5, 'extension din_panel', thickness=8.1),
    'Anderson': Spec('Anderson_Powerpole', 7.9, 10, 24.6, 'extension din_panel', thickness=7.9),
    'Deans_T': Spec('Deans_T_Plug', 6.5, 9.6, 19, 'extension pcb', thickness=7.5),
    'Phoenix_TB': Spec('Terminal_Block', 7.62, 9, 18.3, 'din_panel pcb', thickness=15),
    'SATA': Spec('SATA', 7.25, 7.6, 17.8, 'pcb extension', thickness=6.5),
    'SATA-Power': Spec('SATA', 12.33, 7.6, 17.8, 'pcb extension', thickness=6.5),
    'Molex4': Spec('Molex_4pin', 12, 10.6, 21, 'pcb extension', thickness=8.2),
    'ATX24': Spec('ATX_24pin', 25.8, 12.2, 20.4, 'pcb extension', thickness=9.6),
    'PCIe8': Spec('PCIe_12VHPWR', 9, 12.2, 20.4, 'pcb extension', thickness=9.6),
    '12VHPWR': Spec('PCIe_12VHPWR', 10, 8, 17.6, 'pcb extension', thickness=10.4),
    'JST-XH': Spec('JST_XH', 5.35, 5.8, 10.8, 'pcb din_panel', thickness=5.6),
}

# Mini-Fit Jr. uses a 4.2 mm pitch, while the compact 12VHPWR includes
# a separate 2 mm pitch sense bank below the two 3 mm pitch power rows.
_FIT = {'ATX24': (12,4.2), 'PCIe8': (4,4.2), '12VHPWR': (6,3)}
WIRE_KINDS = {'XT60', 'Anderson', 'Deans_T', 'Phoenix_TB',
              'SATA', 'SATA-Power', 'Molex4', 'JST-XH', *_FIT}


def _arc(x, y, radius, a, b, steps=20):
    return [(x + radius*cos(t), y + radius*sin(t))
            for t in (a+(b-a)*i/steps for i in range(steps+1))]


def _flex(z, end, radius, mat):
    """Circular moulding, alternating raised rings and thin flex grooves."""
    import models as m
    step = (end-z)/5
    for i in range(5):
        r = radius*(1-.075*i)
        m.make('Strain boot', m.disk(0, 0, r), z+i*step, z+(i+.71)*step, mat, .14)
        m.make('Flex neck', m.disk(0, 0, r*.83), z+(i+.71)*step, z+(i+1)*step, mat, .07)


def _iec(kind, plug):
    import generate as g
    import models as m
    spec = SPECS[kind]
    w, h = 2*spec.grip, spec.thickness
    if kind == 'IEC_C13':
        # Chamfered C13, 23 by 15.8 face, vertical openings on 14 mm pitch.
        p = [(-10.5,-7.9), (10.5,-7.9), (11.5,-6.9), (11.5,3.1),
             (6.7,7.9), (-6.7,7.9), (-11.5,3.1), (-11.5,-6.9)]
        pos = [(-7,-2), (7,-2), (0,2)]
        blade, slot = g.rect(1.55,4.65,.15), g.rect(2.46,5.42,.23)
        W, H, L = 31, 23, 15
    elif kind == 'IEC_C19':
        p = g.rect(28,20,2.45)
        pos = [(-6.5,-4), (6.5,-4), (0,4)]
        blade, slot = g.rect(6.25,1.65,.17), g.rect(7.2,2.7,.24)
        W, H, L = 36, 28, 17
    else:
        # Explicit arc contours keep the waists of the figure-eight and
        # cloverleaf open; overlapping circular bores would be non-manifold.
        if kind == 'IEC_C7':
            p = (_arc(4.3,0,3.35,-2.62,2.62,32) + _arc(-4.3,0,3.35,pi-2.62,pi+2.62,32))
            pos = [(-4.3,0), (4.3,0)]
            W, H, L = 22, 13, 10.5
        else:
            p = ([(1.6,-1.6)] + _arc(5,-2.5,3.5,pi,2.5*pi,28)
                 + _arc(0,2.5,3.5,0,pi) + _arc(-5,-2.5,3.5,.5*pi,2*pi,28) + [(-1.6,-1.6)])
            pos = [(-5,-2.5), (5,-2.5), (0,2.5)]
            W, H, L = 23, 18, 11.5
        blade, slot = m.disk(0,0,1.18,28), m.disk(0,0,1.55,32)
    if plug:
        skin = m.ivory if kind == 'IEC_C13' else m.black
        holes = [g.transform(slot,x,y) for x,y in pos]
        m.prism_with_holes('IEC contact block', p, holes, 0, L, skin, .029)
        contact = g.port(blade,.11)
        for cut,(x,y) in zip(holes,pos):
            m.ring('Recessed spring socket',cut,g.transform(contact,x,y),1.8,L,m.brass)
        tail = spec.end - 2.05*min(6.8,.36*h)
        grip_end = spec.grasp_z+5.2 if kind == 'IEC_C13' else tail-1.4
        m.box('Hood',w,h,L,grip_end,skin,r=h*.22,b=.48)
        if kind == 'IEC_C13':
            # The shallow circumferential treads terminate behind the
            # optional grip bars. Their crests are flush with the hood.
            pitch = (tail-1.4-grip_end)/5
            for j in range(5):
                z = grip_end+j*pitch
                m.box('PVC groove',w-.58,h-.74,z,z+.49,skin,r=h*.22,b=.11)
                m.box('Moulded tread',w,h,z+.49,z+pitch,skin,r=h*.22,b=.26)
        m.box('Mould seam',w-.24,h-.24,tail-1.4,tail-1.15,m.grey,r=h*.22,b=.06)
        m.box('Cable shoulder',w,h,tail-1.15,tail,skin,r=h*.22,b=.33)
        _flex(tail, spec.end, min(6.8,.36*h), skin)
    else:
        # Snap-in panel inlet with a raised lip, not a socket face with
        # three painted holes. The longer PE blade is still behind z=0.
        cavity = g.port(p,.08)
        outer = g.rect(W,H,2.6)
        lip = g.rect(W-2.35,H-2.35,2.25)
        m.ring('Inlet lip',lip,cavity,-1.35,0,m.black,.029)
        m.ring('IEC snap frame',outer,cavity,-L-.5,-1.35,m.black,.17)
        m.make('Recess floor',outer,-L-1.8,-L-.5,m.black,.16)
        for x,y in pos:
            tip = -1.15 if y > 0 else -2.8
            m.make('Inlet blade',g.transform(blade,x,y),-L-.5,tip,m.steel,.35)
    return W,H


def _xt_stamp(height, center):
    """Moulded XT60 lettering on the two solder-cup covers.

    Closed contours (including the counters) avoid external font assets and
    remain manifold after bevel. The relief stays inside the grasp envelope.
    """
    import generate as g
    import models as m
    from mathutils import Matrix
    x = [(-.8,-1),(-.4,-1),(0,-.31),(.4,-1),(.8,-1),(.22,0),
         (.8,1),(.4,1),(0,.31),(-.4,1),(-.8,1),(-.22,0)]
    t = [(-.2,-1),(.2,-1),(.2,.64),(.75,.64),(.75,1),(-.75,1),(-.75,.64),(-.2,.64)]
    six = [(-.5,-1),(.49,-1),(.73,-.76),(.73,.04),(.5,.27),(-.36,.27),
           (-.36,.53),(-.25,.64),(.61,.64),(.61,1),(-.49,1),(-.73,.76),(-.73,-.77)]
    counter = g.transform(g.rect(.72,.55,.11),0,-.36)
    glyphs = [(x,[]),(t,[]),(six,[counter]),
              (g.rect(1.46,2,.26),[g.rect(.74,1.28,.12)])]
    amber = g.mat('Stamped nylon',(.8,.365,.008),0,.35)
    for side in (0,pi):
        turn = Matrix.Rotation(side,4,'Z') @ Matrix.Rotation(pi/2,4,'X')
        for i,(outline,holes) in enumerate(glyphs):
            u = (i-1.5)*1.92
            letter = m.prism_with_holes('XT mould mark',g.transform(outline,u,center),
                [g.transform(p,u,center) for p in holes],height/2-.13,height/2-.02,amber,.025)
            letter.data.transform(turn)


def _xt60(plug):
    import generate as g
    import models as m
    spec = SPECS['XT60']
    w, h = 2*spec.grip, spec.thickness
    # 15.8 x 8.1 including the keyed shroud.
    pitch, radius, L = 7.2,1.75,7.7
    def outline(offset):
        a, b = w/2-offset, h/2-offset
        chamfer = h*.253-.55*offset
        return [(-a,-b), (a-chamfer,-b), (a,-b+chamfer), (a,b-chamfer),
                (a-chamfer,b), (-a,b)]
    shell, inner, insert = outline(0), outline(1), outline(1.14)
    centers = [-pitch/2,pitch/2]
    W,H = w+4,h+5
    if plug:
        m.ring('Polarised XT shroud',shell,inner,0,L,m.yellow,.04)
        for x in centers:
            # Four sprung leaves at the open end of each gold bullet contact.
            for j in range(4):
                a = j*pi/2
                sector = (_arc(x,0,radius,a+.031,a+pi/2-.031,9)
                          + _arc(x,0,.54*radius,a+pi/2-.031,a+.031,9))
                m.make('Split bullet',sector,.36,L-1.2,m.brass,.09)
            m.make('Bullet base',m.disk(x,0,radius),L-1.2,L,m.brass,.06)
        m.make('Hood',shell,L,spec.end-5,m.yellow,.17)
        m.box('Rear lock band',w-.31,h-.31,spec.end-5,spec.end-4.55,m.black,r=.75)
        m.box('Solder cup cap',w,h-.26,spec.end-4.55,spec.end,m.yellow,r=.93,b=.29)
        _xt_stamp(h,spec.end-2.275)
    else:
        lip = g.rect(w+1.8,h+1.55,1.1)
        cavity = g.port(shell,.072)
        m.ring('XT rim',lip,cavity,-.52,0,m.yellow,.042)
        outer = g.rect(W,H,1.7)
        m.ring('XT frame',outer,cavity,-L-.5,-.52,m.black,.14)
        m.make('Backing',outer,-L-1.9,-L-.5,m.black,.15)
        cups = [m.disk(x,0,radius+.44) for x in centers]
        m.prism_with_holes('XT dielectric',insert,cups,-L-.5,-.34,m.yellow,.12)
        for x,hole in zip(centers,cups):
            m.ring('Gold bullet socket',hole,m.disk(x,0,radius+.08),-L-.5,-.61,m.brass,.072)
            y = -(h/2+1.63)
            m.box('Polarity',1.23,.23,-.52,-.38,m.yellow,x,y,b=.04)
            if x < 0:
                for sign in (-1,1):
                    m.box('Polarity',.23,.48,-.52,-.38,m.yellow,x,y+sign*.35,b=.04)
    return W,H


def _anderson(plug):
    """PP15/45: opposed half-housings, silver leaf contacts and a dovetail."""
    import generate as g
    import models as m
    upper = [(-3.52,-.37), (-2.75,-.37), (-2.75,2.61), (2.75,2.61),
             (2.75,-.37), (3.52,-.37), (3.52,3.49), (-3.52,3.49)]
    tongue = g.transform(g.rect(5.06,2.27,.35),y=-2.355)
    mouth = [(-2.6,-3.56), (2.6,-3.56), (2.6,-.46),
             (3.59,-.46), (3.59,3.56), (-3.59,3.56), (-3.59,-.46), (-2.6,-.46)]
    for x,mat in [(-3.95,m.red),(3.95,m.black)]:
        if plug:
            m.make('Powerpole guard',g.transform(upper,x),0,8,mat,.034)
            m.make('Powerpole tongue',g.transform(tongue,x),0,8,mat,.034)
            m.box('Silver leaf',3.84,.86,.52,8,m.steel,x,-.79,.17,.25)
            m.box('Wiping ridge',3.84,.31,.65,1.74,m.steel,x,-.205,.11,.14)
            m.box('Key shoulder',7.9,7.16,8,9.65,mat,x,0,.41,.12)
            for s in (-1,1):
                m.box('Mating rail',3.46,.37,8,9.65,mat,x,s*3.765,.11)
            m.box('Overmould',7.9,7.9,9.65,24.6,mat,x,0,.53,.18)
        else:
            # A mirrored tongue occupies the space between the two upper walls.
            m.ring('Stacked shell',g.transform(g.rect(7.9,8.35,.51),x),
                   g.transform(mouth,x),-8.25,0,mat,.031)
            m.box('Counter tongue',5.06,1.24,-8.25,-.22,mat,x,1.84,.29,.09)
            m.box('Wiper',3.84,.86,-8.25,-.44,m.steel,x,.79,.17,.18)
            m.box('Wiping ridge',3.84,.31,-1.4,-.5,m.steel,x,.205,.11,.08)
            m.box('Terminal stop',7.9,8.35,-10.4,-8.25,mat,x,r=.51)
    if not plug:
        m.ring('Pair retainer',g.rect(19.5,12,1.6),g.rect(15.94,8.5,.52),-10.4,-.3,m.grey,.13)
    return 19.5,12


def _deans(plug):
    import generate as g
    import models as m
    holes = []
    for x,a in [(-3.12,0),(3.12,pi/2)]:
        def profile(width, height, y=0):
            return g.transform(g.transform(g.rect(width,height,min(.075,height*.32)),y=y),x,0,a)
        if plug:
            m.make('T blade',profile(4.43,.9,-.26),0,7.7,m.brass,.03)
            m.make('Leaf',profile(4.13,.34,.38),.48,7.7,m.steel,.09)
            m.make('Leaf crown',profile(4.13,.16,.63),1.55,5.6,m.steel,.06)
        else:
            holes.append(profile(4.57,1.61))
            for s in (-1,1):
                m.make('Blade contact',profile(4.14,.064,s*.773),-8,-.84,m.brass,.015)
    if plug:
        m.box('Hood',13,7.5,7.7,16.1,m.red,r=.71,b=.23)
        m.box('Insulator seam',12.6,7.17,16.1,16.52,m.red,r=.63)
        m.box('T cap',13,7.5,16.52,19,m.red,r=.71,b=.23)
    else:
        m.prism_with_holes('T socket',g.rect(13.5,8.12,.71),holes,-8,0,m.red,.026)
        m.box('Spade retainer',13.5,8.12,-9.35,-8,m.black,r=.71)
    return 13.5,8.12


def _phoenix(plug):
    """MSTB 2,5/3-ST: pitch 5.08, three independent screw-clamp wells."""
    import generate as g
    import models as m
    from mathutils import Matrix
    xs = (-5.08,0,5.08)
    nose = [(-7.62,-2.4)]
    for x in xs:
        nose += _arc(x,-1.05,2.48,-2.56,-.58,15)
    nose += [(7.62,-2.4), (7.62,3.53)]
    for x in reversed(xs):
        nose += [(x+1.18,3.53), (x+1.18,2.95), (x-1.18,2.95), (x-1.18,3.53)]
    nose.append((-7.62,3.53))
    if plug:
        holes = [g.transform(g.rect(1.62,1.62,.16),x) for x in xs]
        m.prism_with_holes('Scalloped plug',nose,holes,0,7.45,m.green,.073)
        for x,hole in zip(xs,holes):
            m.ring('Clamp terminal',hole,g.transform(g.rect(1.16,1.16,.12),x),.6,7.45,m.steel)
        m.box('Hood',15.24,15,7.45,13.42,m.green,r=.4,b=.14)
        m.box('Wire entry',15.24,12,13.42,18.3,m.green,0,-1.5,.4,.13)
        # Bake the XZ workplane into the meshes: scene placement overwrites
        # object transforms. The screws sit to the rear of the gripping land.
        turn = Matrix.Rotation(-pi/2,4,'X')
        before = set(g.group.objects)
        m.prism_with_holes('Screw wells',g.transform(g.rect(15.24,4.88,.34),0,-15.86),
                           [m.disk(x,-15.86,2,32) for x in xs],4.5,7.5,m.green,.105)
        for x in xs:
            m.make('Clamp washer',m.disk(x,-15.86,1.92),4.5,6.12,m.steel,.06)
            m.screw(x,-15.86,6.12,1.77)
        for ob in set(g.group.objects)-before:
            ob.data.transform(turn)
    else:
        m.ring('Keyed header',g.rect(18.2,10,.75),g.port(nose,.092),-8,0,m.green,.051)
        m.box('Socket floor',18.2,10,-9.72,-8,m.green,r=.75)
        for x in xs:
            m.box('Terminal post',1,1,-8,-.93,m.steel,x,b=.14)
    return 18.2,10


def _sata(kind, plug):
    """SATA cable and drive blade: data and power keys face opposite ways."""
    import generate as g
    import models as m
    spec = SPECS[kind]
    n = 7 if kind=='SATA' else 15
    width = 2*spec.grip
    a = (1.27*n+1.48)/2
    blade = [(-a,-1.18), (a,-1.18), (a,1.18), (a-1.05,1.18), (a-1.05,-.18), (-a,-.18)]
    if n == 15:
        blade = [(-x,y) for x,y in reversed(blade)]
    nose = g.rect(width-1.38,4.25,.27)
    W,H = width+2.7,8.15
    if plug:
        m.ring('SATA keyway',nose,g.port(blade,.21),0,6.5,m.black,.033)
        m.box('Hood',width,spec.thickness,6.5,15.2,m.black,r=.69,b=.23)
        for j in range(2):
            z = 15.2+1.3*j
            m.box('Gripper waist',width-.66,5.94,z,z+.42,m.black,r=.62)
            m.box('Cable crimp',width,6.5,z+.42,z+1.3,m.black,r=.68,b=.15)
    else:
        outer = g.rect(W,H,.58)
        m.ring('SATA drive frame',outer,g.port(nose,.071),-6.85,0,m.black,.029)
        m.make('SATA floor',outer,-8,-6.85,m.black,.08)
        m.make('Drive blade',blade,-6.85,-.32,m.black,.09)
    for i in range(n):
        x = (i-(n-1)/2)*1.27
        if plug:
            m.box('Wiper',.52,.096,.74,6.5,m.brass,x,-.018,b=.023)
        else:
            # The stagger is visible across the line of drive fingers.
            long_pad = i in ((0,3,6) if n==7 else (2,3,6,9,12))
            m.box('SATA finger',.61,.085,-6.85,-.55 if long_pad else -1.13,
                  m.brass,x,-.1375,b=.024)
    return W,H


def _single_row(kind, plug):
    import generate as g
    import models as m
    spec = SPECS[kind]
    molex = kind == 'Molex4'
    if molex:
        # LP4 peripheral connector: two clipped corners on the same edge.
        nose = [(-10.85,-3.38), (10.85,-3.38), (10.85,1.62), (9.09,3.38),
                (-9.09,3.38), (-10.85,1.62)]
        pitch, mat, L = 5.08,m.ivory,9.3
        W,H = 24.8,9.9
        hole, pin = m.disk(0,0,1.77), m.disk(0,0,1.06)
    else:
        # XHP-4 has one main cavity, polarised by two friction-lock tracks.
        nose = [(-5.23,-2.08), (5.23,-2.08), (5.23,1.55), (4.64,1.55),
                (4.64,2.08), (3.11,2.08), (3.11,1.55), (-3.11,1.55),
                (-3.11,2.08), (-4.64,2.08), (-4.64,1.55), (-5.23,1.55)]
        pitch, mat, L = 2.5,m.coolwhite,5.1
        W,H = 12.4,7
        hole, pin = g.rect(1.21,1.22,.13), g.rect(.64,.64,.05)
    xs = [(i-1.5)*pitch for i in range(4)]
    if plug:
        slots = [g.transform(hole,x) for x in xs]
        m.prism_with_holes('Crimp insert',nose,slots,0,L,mat,.035)
        for x,slot in zip(xs,slots):
            m.ring('Socket ferrule',slot,g.transform(g.port(pin,.087),x),.45,L,m.steel)
        m.box('Hood',2*spec.grip,spec.thickness,L,spec.end,mat,r=.44,b=.18)
    else:
        outer = g.rect(W,H,.67)
        m.ring('Header shell',outer,g.port(nose,.07),-L-.42,0,mat,.028)
        m.make('Terminal back',outer,-L-1.65,-L-.42,mat,.12)
        for x in xs:
            m.make('Header pin',g.transform(pin,x),-L-.42,-.92,m.steel,.26 if molex else .11)
    return W,H


def _fit_contacts(kind):
    count,pitch = _FIT[kind]
    for row in (0,1):
        for col in range(count):
            yield row,col,(col-(count-1)/2)*pitch,(row-.5)*pitch


def _fit(kind, plug):
    """Two-row shrouded PSU headers with individually keyed pin towers."""
    import generate as g
    import models as m
    spec = SPECS[kind]
    small = kind=='12VHPWR'
    w,h = 2*spec.grip, spec.thickness
    W,H = w+2.1, 12.3 if small else 14.75
    # 1 denotes a tower with its lower corners clipped.
    keys = {'ATX24': ('100110011001','011001100110'),
            'PCIe8': ('0111','1100'),
            '12VHPWR': ('111111','000000')}[kind]
    d,L = (1.28,6.1) if small else (1.81,7.85)
    inner = g.rect(d*1.18,d*1.23,.14)
    pin = g.rect(d*.65,d*.65,.07)
    slots = []
    for row,col,x,y in _fit_contacts(kind):
        if keys[row][col]=='1':
            tower = [(-d,-.61*d),(-.61*d,-d),(.61*d,-d),(d,-.61*d),(d,d),(-d,d)]
        else:
            tower = g.rect(2*d,2*d,.13)
        tower = g.transform(tower,x,y)
        if plug:
            aperture = g.transform(inner,x,y)
            m.ring('Polarised contact tower',tower,aperture,0,L,m.black,.042)
            m.ring('Folded crimp',aperture,g.transform(g.port(pin,.12),x,y),.62,L,m.steel,.038)
        else:
            slots.append(g.port(tower,.072))
            m.make('Board pin',g.transform(pin,x,y),-L-.39,-1.35,m.steel,.14)
    if small:
        sense = g.transform(g.rect(8.3,1.74,.15),0,-4.05)
        signal = [g.transform(g.rect(.94,.89,.096),x,-4.05) for x in (-3,-1,1,3)]
        if plug:
            m.prism_with_holes('Sense shroud',sense,signal,2.7,L,m.black,.071)
        else:
            slots.append(g.port(sense,.13))
            for x in (-3,-1,1,3):
                m.box('Sense pin',.48,.48,-L-.39,-1.95,m.brass,x,-4.05,b=.083)
    # Move the grasp to the rear of the latch: pads on the broad faces
    # must not crush the release lever when the closure axis is Y.
    ly, span = (4.1,3.78) if small else (5.6,4.38)
    if plug:
        m.box('Hood',w,h,L,spec.end,m.black,r=.56,b=.16)
        m.box('Retaining hook',span,1.44,1.58,2.95,m.black,0,ly,.14,.17)
        lever_end = L if small else L+3.55
        m.box('Spring latch',span,.77,2.95,lever_end,m.black,0,ly+.335,.15,.12)
        if not small:
            m.box('Latch support',span,ly-.05-h/2,L+.3,L+1.3,m.black,
                  0,(ly-.05+h/2)/2,.13)
            for i in range(3):
                m.box('Release tread',span-.43,.32,L+1.47+i*.69,L+1.89+i*.69,
                      m.black,0,ly+.88,.12)
    else:
        slots.append(g.transform(g.rect(span+.42,1.82,.19),0,ly))
        outside = g.rect(W,H,.78)
        m.prism_with_holes('Keyed PSU header',outside,slots,-L-.39,0,m.black,.026)
        m.make('Pin support',outside,-L-1.55,-L-.39,m.black,.17)
    return W,H


def wire_harness(kind, end, clearance):
    """Bring individually jacketed wires out of the crimp/solder row.

    Keep the first run parallel and inside the grip until clear of both
    finger meshes (including the Y grip on rectangular housings).
    """
    import carriers
    import models as m
    if kind == 'SATA':
        m.box('Flat data cable',8.32,2.38,end,clearance+70,m.red,r=.7,b=.06)
        return
    if kind == 'SATA-Power':
        colors = (m.orange,m.black,m.red,m.black,m.yellow)
        wires = [(3.81*(i-2),0,1.1,c) for i,c in enumerate(colors)]
    elif kind in ('Molex4','JST-XH'):
        if kind=='Molex4':
            pitch,r,colors = 5.08,1.21,(m.yellow,m.black,m.black,m.red)
        else:
            pitch,r,colors = 2.5,.69,(m.black,m.blue,m.yellow,m.red)
        wires = [((i-1.5)*pitch,0,r,c) for i,c in enumerate(colors)]
    elif kind in _FIT:
        colors = ((m.orange,m.orange,m.black,m.red,m.black,m.red,m.black,m.grey,
                   m.blue,m.yellow,m.yellow,m.orange),
                  (m.orange,m.blue,m.black,m.green,m.black,m.black,m.black,m.black,
                   m.red,m.red,m.red,m.black))
        wires = []
        for row,col,x,y in _fit_contacts(kind):
            color = (colors[row][col] if kind=='ATX24' else
                     m.yellow if kind=='PCIe8' and not row and col<3 else m.black)
            wires.append((x,y,.985 if kind=='12VHPWR' else 1.16,color))
        if kind=='12VHPWR':
            wires.extend((x,-4.05,.54,m.grey) for x in (-3,-1,1,3))
    elif kind == 'Phoenix_TB':
        wires = [(x,-1.5,1.28,c) for x,c in zip((-5.08,0,5.08),(m.blue,m.black,m.red))]
    else:
        pitch,r = {'XT60':(7.2,2), 'Anderson':(7.9,1.89), 'Deans_T':(6.24,1.65)}[kind]
        wires = [(-pitch/2,0,r,m.red),(pitch/2,0,r,m.black)]
    for x,y,radius,color in wires:
        carriers.cable([(x,y,end-.12), (x,y,end+7), (x,y,clearance-22),
                        (x,y,clearance), (x+10,y+4,clearance+25),
                        (x+33,y+8,clearance+56)],radius,color)


def build(kind, plug):
    if kind.startswith('IEC_'):
        return _iec(kind,plug)
    if kind in ('SATA','SATA-Power'):
        return _sata(kind,plug)
    if kind in ('Molex4','JST-XH'):
        return _single_row(kind,plug)
    if kind in _FIT:
        return _fit(kind,plug)
    return {'XT60': _xt60, 'Anderson': _anderson,
            'Deans_T': _deans, 'Phoenix_TB': _phoenix}[kind](plug)

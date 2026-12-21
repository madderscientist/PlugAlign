"""Single-edge pin tumbler key and vertical plug. +Y is the cut edge, units mm."""
from math import acos, cos, pi, sin
from connector_spec import Spec

TRAVEL = 23.0
END = 46.0
BOW_WIDTH = 20.0
BOW_THICKNESS = {'plain': 3.0, 'ribbed': 6.4}
SPECS = {
    'PinKey': Spec('07_keys_locks', BOW_THICKNESS['plain']/2, 29, None,
                   'door_lock cabinet_lock', thickness=BOW_WIDTH, symmetry=1),
}


def blade(metal):
    import bpy
    import generate as g
    import models as m

    # Two trapezoidal milling passes per face. Equal removed areas at
    # opposite offsets keep the flat tip centred despite different depths.
    cuts = [(0, 2.4), (1.9, 4.05), (2.5, 4.05), (4.2, 2.25),
            (4.65, 2.25), (6.1, 3.7), (6.8, 3.7), (7.75, 2.7),
            (8.2, 2.7), (9.5, 4.05), (10.2, 4.05), (12.2, 1.96),
            (12.65, 1.96), (14.35, 3.65), (15, 3.65), (16.1, 2.55),
            (16.55, 2.55), (18, 4.05), (18.75, 4.05), (20, 2.78),
            (20.55, 2.78), (21.8, 4.05), (TRAVEL, 4.05)]
    verts, faces = [], []
    for z, peak in cuts:
        back = -2.4 if z == 0 else -4.05
        side = [(1.05, back+.10), (1.05,-2.25), (.75,-2.05), (.75,-.25),
                (1.05,-.05), (1.05,.55), (.45,.75), (.45,1.55),
                (1.05,1.75), (1.05,peak-.10)]
        section = [(.95,back), *side, (.95,peak)]
        section += [(-x,y) for x,y in reversed(section)]
        n = len(section)
        start = len(verts)
        verts.extend((x,y,z) for x,y in section)
        if not start:
            faces.append(tuple(reversed(range(n))))
        else:
            for i in range(n):
                a, b = start+i, start+(i+1)%n
                faces.append((a-n,b-n,b,a))
    faces.append(tuple(range(start,start+n)))
    mesh = bpy.data.meshes.new('Milled key blade')
    mesh.from_pydata(verts, [], faces)
    mesh.update()
    ob = bpy.data.objects.new(mesh.name, mesh)
    g.group.objects.link(ob)
    mesh.materials.append(metal)
    # Probe the slanted cuts on each broad face, not the uncut spine.
    for sign in (-1,1):
        for i in (2, 9, 14):
            z, top = cuts[i]
            m.cue(ob, f'Bitting {sign:+d}/{i}', [
                (sign*1.05, y, z+dz) for dz in (0, .55, 1.1)
                for y in (1.84, top-dz*1.05-.16)])


def bow(style, metal):
    import generate as g
    import models as m
    from mathutils import Matrix

    rubber = style == 'ribbed'
    m.box('Key shoulder', 2.1, 10.6, TRAVEL, 27, metal, r=.19, b=.06)
    half = BOW_THICKNESS[style]/2
    skin = half-.45 if rubber else half
    # Draw the bow and its through-hole in YZ, then extrude along X.
    outside = g.transform(g.rect(BOW_WIDTH, END-27, 5 if rubber else 2.1), 0, (END+27)/2)
    hole = g.transform(g.rect(9, 3.6, 1.55 if rubber else .9), 0, 42.15)
    head = m.ring('Hood', outside, hole, -skin, skin, m.black if rubber else metal,
                  .49 if rubber else .19)
    head.data.transform(Matrix(((0,0,1),(1,0,0),(0,1,0))).to_4x4())
    head.data.update()
    if rubber:
        for s in (-1,1):
            for i in range(6):
                z = 29.7+i*1.68
                m.box('Overgrip', .75, 14, z, z+.87, m.black, s*(half-.375), r=.33, b=.18)


def cylinder():
    import generate as g
    import models as m

    # The wider entry relief balances the first moment of the two wards
    # about y=0. The narrow lands enter only the deep grooves at +Y.
    relief = .60*.68*1.15/(1.36*2.875)
    edge = [(1.25,-4.4), (1.25,.81), (.65,.81), (.65,1.49),
            (1.25,1.49), (1.25,2.195), (1.25+relief,2.195),
            (1.25+relief,3.555), (1.25,3.555), (1.25,4.4)]
    slot = edge + [(-x,y) for x,y in reversed(edge)]
    finish = g.R.choice((m.brass, m.steel))
    face = m.prism_with_holes('Lock plug', m.disk(0,0,6.35,80), [slot], -.48, 0, finish)
    for s in (-1,1):
        # Four points on the ward and two on its flanking rim distinguish
        # the step even when viewed obliquely along the long slot.
        ward = [(s*x,y,0) for x in (.72,1.11) for y in (.87,1.43)]
        ward.extend((s*1.44,y,0) for y in (.32,1.98))
        m.cue(face, f'Keyway ward {s:+d}', ward)
    m.prism_with_holes('Dark keyway', m.disk(0,0,6.35,80), [slot], -24, -.48, m.black)
    m.make('Keyway floor', m.disk(0,0,6.35,80), -25, -24, m.black)


def build(kind, plug, style='plain'):
    import models as m

    if plug:
        metal = m.brass if style == 'plain' else m.steel
        blade(metal)
        bow(style, metal)
    else:
        cylinder()
    return 12.7, 12.7


def mount(site, style):
    import generate as g
    import models as m
    import rich

    # The barrel passes through the furniture and the escutcheon. Leave
    # a dark running clearance all around the rotating 12.7 mm cylinder.
    bore = m.disk(0,0,6.49,80)
    m.ring('Barrel seat', m.disk(0,0,6.74,80), bore, -25, -.31, m.black)
    journal = m.disk(0,0,6.76,80)
    satin = g.mat('Satin chrome', (.49,.51,.52), .84,.36)
    rich.grain(satin,g.R,True)
    trim = m.brass if style == 'gasket' else satin
    if site == 'door_lock':
        # Euro profile with tangent circular foot and 10 mm lower stem.
        a = acos(5/8.5)
        top = [(8.5*cos(t),8.5*sin(t)) for t in
               (-a+(pi+2*a)*i/64 for i in range(65))]
        foot = [(5*cos(pi+i*pi/32), -16+5*sin(pi+i*pi/32)) for i in range(33)]
        profile = top + foot
        m.ring('Euro profile', profile, journal, -25, -.07, trim, .12)
        clearance = [(x*1.025, y*1.016) for x,y in profile]
        plate = g.transform(g.rect(39,73,14),0,-6)
        m.ring('Door escutcheon', plate, clearance, -5.2,-1.36, satin,.59)
        if style == 'gasket':
            seal = g.transform(g.rect(40,74,14.5),0,-6)
            m.ring('Escutcheon seal',seal,clearance,-5.8,-5.2,m.black,.14)
        for y in (21,-33):
            m.screw(0,y,-1.36,2.32)
        paint = g.mat('Painted steel',(.24,.275,.30),.53,.41)
        rich.grain(paint,g.R,True)
        m.ring('Steel door',g.rect(340,530),clearance,-39,
               -5.8 if style == 'gasket' else -5.2,paint,.12)
    else:
        outer = m.disk(0,0,10.9,80)
        m.ring('Cam lock collar', outer, journal,-7,-.15, satin,.53)
        m.ring('Retainer',m.disk(0,0,11.8,80),outer,-7,-5.83,trim,.22)
        screws = [(x,y) for x in (-15,15) for y in (-15,15)]
        holes = [journal] + [m.disk(x,y,1.92) for x,y in screws]
        m.prism_with_holes('Stamped backplate',g.rect(40,40,3.4),holes,-9,-7,trim,.35)
        for x,y in screws:
            m.screw(x,y,-7,2.56)
        for s in (-1,1):
            m.box('Rolled edge',29,1.2,-7,-6.29,trim,y=s*18.57,r=.49,b=.29)
            for t in (-1,1):
                m.box('Press rib',6.1,3.8,-7,-6.58,trim,x=s*15.1,y=t*7.4,r=1.7,b=.19)
        panel = g.mat('Cabinet enamel',(.16,.185,.2) if style=='plain' else (.72,.67,.55),.34,.39)
        rich.grain(panel,g.R,True)
        m.ring('Metal drawer front',g.rect(325,160),journal,-29,-9,panel,.28)

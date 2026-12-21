"""Circular couplers, mains and vehicle connectors (millimetres).

The tool grasps the cable end; its shroud can lead even when it carries
female contacts (e.g. GX16). Profiles are in one shared mating-plane frame:
do not mirror a pin map a second time when building its socket.
"""
from math import asin, atan2, cos, hypot, pi, sin

from connector_spec import Spec


SPECS = {
    # One mechanical key, even for rotationally symmetric pin patterns.
    'M12': Spec('M12_M8_Sensor', 7.5, 15, 43, 'din_panel extension'),
    'M8': Spec('M12_M8_Sensor', 5.2, 11, 32, 'din_panel extension'),
    'GX16': Spec('GX16-4', 10, 4, 42, 'din_panel extension'),
    'MIL5015': Spec('MIL_Aviation_5015', 21.7, 9, 69, 'din_panel'),
    'SpeakON': Spec('SpeakON', 13, 19, 74, 'audio_panel rack'),
    # Unpolarised L/N, and inline earth on Type L: 180 degrees is equivalent.
    'Europlug': Spec('Europlug_TypeC', 17.5, 21, 53, 'wall extension', thickness=13.7, symmetry=2),
    'Type-L': Spec('Type_L_Italy', 15.2, 21, 52, 'wall extension', thickness=14.6, symmetry=2),
    'Type-N': Spec('Type_N_Brazil', 17, 21, 57, 'wall extension', thickness=17.5),
    'Type-E': Spec('Type_E_France', 17.5, 22, 57, 'wall extension'),
    'Type-K': Spec('Type_K_Denmark', 17.6, 22, 56, 'wall extension'),
    'Type-H': Spec('Type_H_Israel', 17, 22, 56, 'wall extension'),
    'Type-D': Spec('Type_D_M_India', 18.5, 24, 59, 'wall extension'),
    'NEMA-L21': Spec('NEMA_TwistLock_14', 28, 25, 77, 'din_panel extension'),
    'OBD2': Spec('OBD2_J1962', 22.2, 18.5, 68, 'dash', thickness=23.4),
    'EV-Type2': Spec('EV_Type2_J1772_CCS', 26, 46, 135, 'ev_post'),
    'EV-J1772': Spec('EV_Type2_J1772_CCS', 23.5, 42, 129, 'ev_post'),
    'EV-CCS': Spec('EV_Type2_J1772_CCS', 26.5, 54, 149, 'ev_post'),
    'EV-GBT': Spec('EV_GB_T', 26, 46, 135, 'ev_post'),
    'EV-CHAdeMO': Spec('EV_CHAdeMO', 27, 54, 147, 'ev_post'),
}


def _keyed(r, keys):
    """CCW pilot with radial keys: (angle, half-angle, signed projection)."""
    points = []
    for i, (angle, half, projection) in enumerate(keys):
        start, stop = angle - half, angle + half
        next_angle, next_half, _ = keys[(i + 1) % len(keys)]
        end = next_angle - next_half + (2*pi if i == len(keys)-1 else 0)
        points.extend((rho*cos(a), rho*sin(a)) for a, rho in
                      ((start, r), (start, r+projection), (stop, r+projection)))
        n = max(1, round((end-stop)*12))
        points.extend((r*cos(stop+(end-stop)*j/n), r*sin(stop+(end-stop)*j/n)) for j in range(n))
    return points


def _fluted(r, grooves, depth):
    return [((r-d)*cos((k+a)*2*pi/grooves), (r-d)*sin((k+a)*2*pi/grooves))
            for k in range(grooves) for a, d in ((0, 0), (.4, 0), (.7, depth))]


def _grip(r, grooves=0, depth=0):
    # Narrow wrench flats give positive contact on both sides of the Panda
    # pad's central V groove. Keep the stated X opening and the curved crown.
    radius, angle = hypot(r, 3.35), atan2(3.35, r)
    n = grooves//2 or 32
    step = (pi-2*angle)/n
    points = [(r, 3.35)]
    for i in range(n):
        if grooves:
            a = angle+(i+.5)*step
            points.append(((radius-depth)*cos(a), (radius-depth)*sin(a)))
        a = angle+(i+1)*step
        points.append((radius*cos(a), radius*sin(a)))
    return points + [(-x, -y) for x, y in points]


def _loft(name, sections, mat, bevel=0):
    """Join CCW cross-sections with matching vertex counts, no boolean cuts."""
    import bpy
    import generate as g
    n = len(sections[0][1])
    verts = [(x, y, z) for z, p in sections for x, y in p]
    faces = [tuple(reversed(range(n))), tuple(range(len(verts)-n, len(verts)))]
    for j in range(0, len(verts)-n, n):
        for i in range(n):
            a, b = j+i, j+(i+1) % n
            faces.append((a, b, b+n, a+n))
    mesh = bpy.data.meshes.new(name)
    mesh.from_pydata(verts, [], faces)
    mesh.update()
    ob = bpy.data.objects.new(name, mesh)
    g.group.objects.link(ob)
    mesh.materials.append(mat)
    if bevel:
        g.bevel(ob, bevel)


def _thread(r, z, turns, pitch, depth, mat):
    """Single start external thread on a 64-sided barrel; truncate both crests."""
    import bpy
    import generate as g
    verts, faces = [], [(0, 1, 2, 3)]
    for i in range(turns*64+1):
        a = 2*pi*i/64
        for radius, dz in ((r, -.39), (r+depth, -.09), (r+depth, .09), (r, .39)):
            verts.append((radius*cos(a), radius*sin(a), z + pitch*(i/64+dz)))
        if i:
            for k in range(4):
                p, q = 4*i+k, 4*i+(k+1) % 4
                faces.append((p-4, p, q, q-4))
    faces.append(tuple(reversed(range(len(verts)-4, len(verts)))))
    mesh = bpy.data.meshes.new('Coupling thread')
    mesh.from_pydata(verts, [], faces)
    mesh.update()
    ob = bpy.data.objects.new('Coupling thread', mesh)
    g.group.objects.link(ob)
    mesh.materials.append(mat)


def _boot(r, z, end, mat):
    import models as m
    pitch = (end-z)/5
    for j in range(5):
        a = z+j*pitch
        b = a+.74*pitch
        m.make('Flex bead', m.disk(0, 0, r*(1-.063*j)), a, b, mat, .08*pitch)
        m.make('Flex neck', m.disk(0, 0, r*(.73-.04*j)), b, a+pitch, mat, .04*pitch)


def _sensor(kind, plug):
    """M12 A-code (4 poles) and M8 (3 poles), both with a 1 mm thread pitch."""
    import models as m
    large = kind == 'M12'
    s = SPECS[kind]
    r, inside, length, turns = (6, 4.26, 8, 6) if large else (4, 2.74, 6, 4)
    width = 19.6 if large else 14
    radius = .5 if large else .46
    pins = ([(x, y) for x in (-1.75, 1.75) for y in (-1.75, 1.75)] if large
            else [(-1.32, -.82), (1.32, -.82), (0, 1.54)])
    key_depth = inside*.18
    bore = _keyed(inside, [(-pi/2, .19, -key_depth)])
    insert = _keyed(inside-.1, [(-pi/2, .23, -key_depth)])
    if plug:
        # The leading crest, rather than a recessed pin, defines first contact.
        m.ring('Lead crest', m.disk(0, 0, r, 64), bore, 0, .53, m.steel, .017)
        m.ring('Thread root', m.disk(0, 0, r-.37, 64), bore, .53, length, m.steel, .02)
        _thread(r-.37, 1.03, turns, 1, .37, m.steel)
        m.make('Pin carrier', bore, length-.94, length, m.black, .03)
        for x, y in pins:
            m.make('Sensor pin', m.disk(x, y, radius, 24), .68, length-.94, m.brass, .21)
        m.make('Coupling nut', _fluted(s.grip-.16, 48, .21), length, s.grasp_z-1.3, m.steel, .041)
        m.make('Code band', m.disk(0, 0, r), s.grasp_z-1.3, s.grasp_z-.72, m.green if large else m.red)
        back = s.end-13 if large else s.end-10
        m.make('Overmould', _grip(s.grip), s.grasp_z-.72, back, m.black, .52 if large else .26)
        m.make('Tail hex', m.disk(0, 0, s.grip-.4, 6), back, back+3, m.grey, .27)
        _boot(.73*s.grip, back+3, s.end, m.black)
    else:
        mat = m.grey if large else m.red
        # A single anti-rotation flat on the fixed shell follows the A key.
        # Its two shoulders remain exposed when the plug covers the insert.
        outside = r+1.25
        flat = -outside*cos(5*pi/32)
        outline = [(x, y) for x, y in m.disk(0, 0, outside, 64) if y >= flat-1e-6]
        nose = m.ring('Socket nose', outline, m.disk(0, 0, r+.04, 64),
                      -length, 0, m.steel, .015)
        edge = outside*sin(5*pi/32)-.08
        m.cue(nose, 'Shell flat', [(x, flat, z) for x in (-edge, edge) for z in (-1.18, -.07)])
        core = m.prism_with_holes('Coded dielectric', insert, [m.disk(x, y, radius+.21, 20) for x, y in pins],
                                  -length, -.34, mat, .045)
        lip = inside-.1
        m.cue(core, 'A keyway', [(sign*x, y, -.34) for sign in (-1, 1) for x, y in (
            ((lip-key_depth)*sin(.23)-.08, -(lip-key_depth)*cos(.23)+.08),
            (lip*sin(.23)+.12, -lip*cos(.23)+.15))])
        for x, y in pins:
            m.ring('Gold sleeve', m.disk(x, y, radius+.21, 20), m.disk(x, y, radius+.06, 20),
                   -length, -.69, m.brass, .018)
        m.make('Well', m.disk(0, 0, r+1.2), -length-.28, -length, m.black, .05)
        m.make('Panel nut', m.disk(0, 0, width/2, 6), -length-3.8, -length-.28, m.steel, .26)
    return width, width


def _pressed_pilot(bore, radius, half_angle, depth, height, mat):
    """The inward guide rib leaves a recess on the unthreaded entry lip."""
    import models as m
    outside = _keyed(radius, [(pi/2, half_angle, -depth)])
    nose = m.ring('Pressed pilot', outside, bore, -height, 0, mat, .07*height)
    # Probe the exposed vertical recess and both shoulders. A strip of the
    # contact plane alone disappears in the shadow of the coupling collar.
    x, y = outside[1]
    samples = [(sign*.45*x, y, z) for sign in (-1, 1) for z in (-.84*height, -.16*height)]
    x, y = outside[0]
    samples.extend((sign*(x+.15*height), y-.2*height, 0) for sign in (-1, 1))
    m.cue(nose, 'Pressed keyway', samples)


def _gx16(plug):
    """GX16-4: recessed cable contacts; four round pins in the panel half."""
    import models as m
    pins = [(x, y) for x in (-2.42, 2.42) for y in (-2.42, 2.42)]
    if plug:
        core = _keyed(6.05, [(pi/2, .23, -1.05)])
        m.prism_with_holes('Keyed phenolic nose', core, [m.disk(x, y, 1.42, 28) for x, y in pins],
                           0, 9.8, m.black, .025)
        for x, y in pins:
            m.ring('Crimp socket', m.disk(x, y, 1.42, 28), m.disk(x, y, 1.29, 28),
                   .23, 9.8, m.brass, .03)
        sleeve = m.disk(0, 0, 8.12, 64)
        m.ring('Lip', m.disk(0, 0, 9.85, 64), sleeve, 1.5, 3.1, m.steel, .15)
        m.ring('Ferrule', _grip(10, 56, .27), sleeve, 3.1, 9.8, m.steel, .035)
        m.make('Ferrule band', _grip(10), 9.8, 13.8, m.steel, .15)
        m.make('Gasket', m.disk(0, 0, 8.55), 13.8, 14.5, m.black, .1)
        m.make('Backshell', m.disk(0, 0, 8.8, 64), 14.5, 25, m.steel, .44)
        m.make('Crimp neck', m.disk(0, 0, 6.8), 25, 28.5, m.steel, .31)
        m.box('Cord clamp', 17.8, 8, 28.5, 33, m.steel, r=2, b=.43)
        for side in (-1, 1):
            m.screw(6.5*side, 0, 33, 1.65)
        _boot(4.15, 33, SPECS['GX16'].end, m.black)
    else:
        bore = _keyed(6.11, [(pi/2, .21, -1.05)])
        _pressed_pilot(bore, 7.58, .22, 1.05, 1.55, m.steel)
        m.ring('M16 mount', m.disk(0, 0, 7.58, 64), bore, -9, -1.55, m.steel, .025)
        _thread(7.58, -8.1, 6, 1, .42, m.steel)
        m.make('Panel insulator', bore, -9, -8.37, m.black, .07)
        for x, y in pins:
            m.make('Panel contact', m.disk(x, y, 1.23, 28), -8.37, -.57, m.brass, .42)
        m.make('Hex locknut', m.disk(0, 0, 11.2, 6), -11.9, -9, m.steel, .25)
        m.make('Washer', m.disk(0, 0, 10.2, 64), -12.6, -11.9, m.black, .15)
    return 22.4, 20.4


def _mil(plug):
    """Olive circular body and staggered 16-way insert from the reference pair."""
    import models as m
    import generate as g
    olive = g.mat('Olive conversion coat', (.27, .245, .135), .77, .36)
    pins = [(x*4.95, y*5.55) for x in range(-2, 3)
            for y in ((.5, -.5) if abs(x) == 2 else
                      (1.5, .5, -.5, -1.5) if x else (1, 0, -1, -2))]
    if plug:
        p = _keyed(16.52, [(pi/2, .13, -1.2)])
        q = _keyed(14.72, [(pi/2, .15, -1.2)])
        m.ring('Guide shell', p, q, 0, 14, olive, .045)
        m.make('Ceramic insert', q, 12.1, 14, m.blue, .14)
        for x, y in pins:
            m.make('Signal pin', m.disk(x, y, 1.03, 20), 1.76, 12.1, m.steel, .49)
        m.ring('Coupling flange', m.disk(0, 0, 21.5, 80), m.disk(0, 0, 19.25, 80),
               5.1, 8, olive, .29)
        m.ring('Ferrule', _grip(21.7, 80, .43), m.disk(0, 0, 19.25, 80), 8, 14, olive, .047)
        m.make('Back ring', _grip(21.7), 14, 20.7, olive, .36)
        m.make('Weather seal', m.disk(0, 0, 18), 20.7, 21.7, m.black, .15)
        m.make('Cable adapter', m.disk(0, 0, 18.8, 64), 21.7, 33, olive, .38)
        _loft('Compression cone', [(33, m.disk(0, 0, 18.8)), (42, m.disk(0, 0, 12))], olive, .32)
        m.make('Gland', m.disk(0, 0, 14.3, 6), 42, 50, olive, .52)
        _boot(10.5, 50, SPECS['MIL5015'].end, m.black)
    else:
        bore = _keyed(16.61, [(pi/2, .12, -1.2)])
        insert = _keyed(14.36, [(pi/2, .17, -1.2)])
        _pressed_pilot(bore, 18.52, .14, 1.2, 2.2, olive)
        m.ring('Threaded receptacle', m.disk(0, 0, 18.52, 64), bore, -14.5, -2.2, olive, .045)
        _thread(18.52, -13.3, 7, 1.48, .53, olive)
        # Offset tessellation phases (not hole centres) to avoid collinear cap
        # diagonals through several aligned holes under the bevel modifier.
        sockets = [g.transform(g.regular(24, 1.26), x, y, i*.037) for i, (x, y) in enumerate(pins)]
        m.prism_with_holes('Blue insert', insert, sockets, -14.5, -.4, m.blue, .085)
        m.box('Flange bed', 48, 48, -15.1, -14.5, m.black, r=3.4)
        m.box('Square flange', 48, 48, -18, -15.1, olive, r=3.4, b=.54)
        for x in (-18.4, 18.4):
            for y in (-18.4, 18.4):
                m.screw(x, y, -14.5, 2.5)
    return 48, 48


def _speakon(plug):
    """NL4-style cable housing: unequal bayonet keys, four radial wipers."""
    import models as m
    import generate as g
    if plug:
        nose = _keyed(8.6, [(pi/2, .23, 1.4), (3*pi/2, .11, 1.2)])
        sleeve = m.ring('Bayonet sleeve', nose, m.disk(0, 0, 5.54, 64), 0, 16.8, m.steel, .036)
        edge = 10*sin(.23)-.12
        m.cue(sleeve, 'Wide lug', [(x, 10*cos(.23), z)
                                   for x in (-edge, edge) for z in (1, 6, 12)])
        for a in (.25*pi, .75*pi, 1.25*pi, 1.75*pi):
            spring = g.transform(g.rect(1.62, .29), 0, 0, a-pi/2)
            m.make('Silver wiper', g.transform(spring, 5.39*cos(a), 5.39*sin(a)), 2, 16.8, m.steel, .052)
        m.make('Overmould', _grip(13), 16.8, 46.3, m.black, .78)
        m.box('Release slide', 7.7, 2.5, 23.9, 42, m.steel, y=13, r=.83, b=.46)
        for j in range(5):
            m.box('Thumb groove', 6.9, .6, 28+2.15*j, 29+2.15*j, m.steel, y=14.42, b=.15)
        m.make('Coupling seam', m.disk(0, 0, 11.92), 46.3, 46.94, m.grey, .09)
        _loft('Blue gland', [(46.94, _fluted(12.87, 32, .31)), (61, _fluted(12.5, 32, .4)),
                             (70, _fluted(9, 32, .31))], m.blue, .11)
        m.make('Cord bushing', m.disk(0, 0, 7), 70, SPECS['SpeakON'].end, m.black, .46)
    else:
        bore = _keyed(8.67, [(pi/2, .25, 1.41), (3*pi/2, .13, 1.22)])
        entry = m.ring('Entry', m.disk(0, 0, 11.8, 64), bore, -3.3, 0, m.grey, .04)
        for label, sign, radius, half in (('Wide slot', 1, 10.08, .25), ('Narrow slot', -1, 9.89, .13)):
            edge = radius*sin(half)
            tip = radius*cos(half)
            m.cue(entry, label, [(side*x, sign*y, 0) for side in (-1, 1) for x, y in (
                (edge-.12, tip+.1), (edge+.15, tip-.12), (8.67*sin(half)+.15, 8.67*cos(half)+.12))])
        m.ring('Locking recess', m.disk(0, 0, 11.5), m.disk(0, 0, 10.3), -17, -3.3, m.black)
        m.ring('Contact drum', m.disk(0, 0, 5.16), m.disk(0, 0, 2.98), -17, -.57, m.grey, .14)
        m.ring('Mount flange', g.rect(26, 31, 2.75), m.disk(0, 0, 11.5), -7.5, -3.3, m.black, .25)
        for side in (-1, 1):
            m.screw(side*9.5, -side*12, -3.3, 1.88)
        m.make('Backstop', m.disk(0, 0, 11.5), -18.3, -17, m.black, .12)
    return 26, 31


def _flat_ac(kind, plug):
    """Two-pin Europlug, inline Italian 10 A, and 3 mm-offset Brazilian 10 A."""
    import models as m
    import generate as g
    s = SPECS[kind]
    euro = kind == 'Europlug'
    italy = kind == 'Type-L'
    size = (42, 22) if euro else (37, 21) if italy else (43, 25)
    y = 0 if euro or italy else -1
    # The flexible Europlug pins converge towards their free ends. The two
    # heights on the tapered insulation and tip share one continuous centreline.
    pitch = 18.3 if euro else 19
    pins = [(sign*pitch/2, y) for sign in (-1, 1)]
    if not euro:
        pins.append((0, 0 if italy else 2))
    color = m.coolwhite if italy else m.black
    if plug:
        for x, y in pins:
            dx = .275 if euro and x > 0 else -.275 if euro else 0
            if x:
                _loft('Metal tip', [(0, m.disk(x-dx, y, 2)), (9, m.disk(x, y, 2))], m.steel, .045)
                _loft('Insulated pin', [(9, m.disk(x, y, 1.89)), (19, m.disk(x+dx, y, 1.89))], color, .068)
            else:
                m.make('Centre pin', m.disk(x, y, 2), 0, 19, m.steel, .048)
        r, h = s.grip, s.thickness/2
        front = [(r, 3.45), (r-4.3, h), (-r+4.3, h), (-r, 3.45),
                 (-r, -3.45), (-r+4.3, -h), (r-4.3, -h), (r, -3.45)]
        m.make('Hood', front, 19, 31, color, .54)
        # The flat fan tapers to an oval flex with shallow transverse ridges.
        sections = [(31, front)]
        for i in range(1, 8):
            for phase, raised in ((-.51, -.04), (0, .026)):
                t = (i+phase)/7
                z = 31+(s.end-39)*t
                sections.append((z, [(x*(1-.58*t), y*(1-(1-4.8/h)*t+raised)) for x, y in front]))
        _loft('Fluted fan', sections, color, .084)
        _boot(5, s.end-8, s.end, color)
    else:
        r = 2.35 if euro else 2.12
        holes = [m.disk(x, y, r, 28) for x, y in pins]
        if italy:
            face = g.rect(31.5, 15, 2)
        else:
            a, b = (18.9, 8.3) if euro else (19, 10.2)
            face = [(a, 2), (a-6.3, b), (-a+6.3, b), (-a, 2),
                    (-a, -2), (-a+6.3, -b), (a-6.3, -b), (a, -2)]
        m.prism_with_holes('Keyed outlet', face, holes, -19.8, 0, m.coolwhite, .039)
        outside = g.rect(*size, 2.6)
        m.ring('Recess border', outside, face, -19.8, -.46, m.ivory, .23)
        m.make('Shutters', outside, -20.8, -19.8, m.black, .12)
    return size


def _national(kind, plug):
    """Round pin variants. The Type E protective earth belongs to the outlet."""
    import models as m
    import generate as g
    s = SPECS[kind]
    dk, il, fr, ind = (kind == 'Type-'+suffix for suffix in ('K', 'H', 'E', 'D'))
    length, radius, dx, y = {
        'Type-K': (19, 2.4, 9.5, 13/3),
        'Type-H': (19, 2.25, 9.5, 9.5/3),
        'Type-E': (19, 2.4, 9.5, 0),
        'Type-D': (20.6, 2.55, 9.55, -7.4),
    }[kind]
    poles = [(x, y, radius, 5.7 if ind else 0) for x in (-dx, dx)]
    if il or ind:
        poles.append((0, -2*y, 3.55 if ind else 2.25, 0))
    # A flat top and a semicircular lower edge distinguish the Danish earth.
    def d_pin(clearance):
        r = 3.25+clearance
        return [(r*cos(pi+i*pi/28), -2*y+r*sin(pi+i*pi/28)) for i in range(29)] + [
                (r, -2*y+.75+clearance), (-r, -2*y+.75+clearance)]
    size = (49, 51) if ind else (47, 47)
    if plug:
        for x, py, r, first in poles:
            end = length-1.2 if il else length
            m.make('Pole', m.disk(x, py, r), first, end, m.brass if ind else m.steel, .062)
            if il:
                m.make('Insulator skirt', m.disk(x, py, r+.67), end, length, m.black, .15)
        if dk:
            m.make('D earth', d_pin(0), 5, length, m.steel, .19)
        color = m.black if dk else m.ivory if ind else m.coolwhite
        profile = ([(-18.5, -12), (-14, -19), (-9, -20.5), (9, -20.5),
                    (14, -19), (18.5, -12), (18.5, 3.6), (8, 18),
                    (4, 20.5), (-4, 20.5), (-8, 18), (-18.5, 3.6)]
                   if ind else _grip(s.grip))
        seam = length+15
        if fr:
            m.prism_with_holes('Moulded cap', profile, [m.disk(0, 10, 3.35)], length, seam, color, .31)
            m.ring('Earth spring', m.disk(0, 10, 3.35), m.disk(0, 10, 2.54), length+.7, seam, m.brass, .1)
        else:
            m.make('Moulded cap', profile, length, seam, color, .87)
        m.make('Case seam', [(x*.97, py*.97) for x, py in profile], seam, seam+.48, m.grey, .07)
        m.make('Rear cap', profile, seam+.48, s.end-13, color, 1.13)
        if ind:
            for x in (-10, 10):
                m.screw(x, -6, s.end-13, 1.83)
        _boot(6.82, s.end-13, s.end, color)
    else:
        holes = []
        for x, py, r, _ in poles:
            if il:
                # SI 32 dual aperture: modern round pins and older angled blades.
                dual = _keyed(r+.13, [(pi/2, .54, .52), (3*pi/2, .54, .52)])
                holes.append(g.transform(dual, x, py, -pi/4 if x > 0 else pi/4 if x else 0))
            else:
                holes.append(m.disk(x, py, r+.114))
        if dk:
            holes.append(d_pin(.15))
        surround = g.rect(*size, 3.5)
        face = g.rect(42, 46, 5.4) if ind else m.disk(0, 0, 19.55, 72)
        depth = 22.1
        if fr:
            # Flush/retracting French outlet at rest. The 14 mm fixed PE stud
            # terminates below the moving face so the first contact is planar.
            m.prism_with_holes('Flush shutter', face, holes+[m.disk(0, 10, 2.82)],
                               -1.35, 0, m.coolwhite, .052)
            stud = m.make('Earth stud', m.disk(0, 10, 2.4), -15, -1, m.brass, .87)
            m.cue(stud, 'Earth stud', [(x, 10+y, -1) for x in (-.98, .98) for y in (-.98, .98)])
            m.prism_with_holes('Socket floor', face, holes, -depth, -15, m.coolwhite, .12)
        else:
            screw_y = -1 if dk else 10.4 if il else 4
            m.prism_with_holes('Outlet', face, holes+[m.disk(0, screw_y, 2.43)],
                               -depth, 0, m.coolwhite, .045)
            m.make('Screw seat', m.disk(0, screw_y, 2.43), -depth, -.84, m.grey)
            m.screw(0, screw_y, -.84, 2.17)
        m.ring('Wall escutcheon', surround, face, -depth, -.34, m.white, .35)
        m.make('Dark shutter', surround, -depth-1, -depth, m.black)
    return size


def _twist(plug):
    """L21: concentric earth and four curved locking blades, one hooked key."""
    import models as m
    import generate as g
    def blade(k, relief=False):
        angle = .24+k*pi/2
        a, b = angle-(.13 if relief else .405), angle+.38
        arc = [a+(b-a)*j/16 for j in range(17)]
        pts = [(16.05*cos(t), 16.05*sin(t)) for t in arc]
        if k == 1:
            pts.extend((11.46*cos(t), 11.46*sin(t)) for t in (b, b-.139))
            arc = [a+(b-.139-a)*j/16 for j in range(17)]
        return pts + [(14.43*cos(t), 14.43*sin(t)) for t in reversed(arc)]
    if plug:
        m.make('Central earth pin', m.disk(0, 0, 2.95), 0, 20, m.brass, .074)
        for k in range(4):
            for z, t, relieved in ((0, 4, False), (4, 8.2, True), (8.2, 20, False)):
                m.make('Locking blade', blade(k, relieved), z, t, m.steel, .084)
        m.make('Face insert', m.disk(0, 0, 24.8, 64), 20, 23.2, m.coolwhite, .36)
        for side in (-1, 1):
            m.make('Front stud', m.disk(20.3*side, -4.9*side, 2), 19.52, 20, m.steel, .16)
        m.make('Moulded cap', _grip(28), 23.2, 46, m.black, .98)
        for j in range(4):
            m.make('Clamp ring', m.disk(0, 0, 27.6 if j % 2 == 0 else 26.85, 64),
                   46+2.2*j, 48.2+2.2*j, m.black, .42)
        m.make('Cord clamp', m.disk(0, 0, 25), 54.8, 63, m.black, .86)
        for side in (-1, 1):
            m.screw(18*side, 0, 63, 2.8)
        _boot(10.24, 63, SPECS['NEMA-L21'].end, m.black)
    else:
        holes = [g.port(blade(k), .17) for k in range(4)] + [m.disk(0, 0, 3.11)]
        rim = m.disk(0, 0, 22.75, 72)
        insert = m.prism_with_holes('Twist-lock insert', rim, holes, -20.5, 0, m.black, .054)
        # Only the second opening has a radial return. Follow the long edge
        # of that leg, including its inner end and turn onto the outer arc.
        end = .24+pi/2+.38
        m.cue(insert, 'Hooked keyway', [(r*cos(end+dt), r*sin(end+dt), 0) for r, dt in (
            (11.6, .03), (12.9, .03), (14.4, .03), (16.1, .03), (16.4, -.09), (16.4, -.22))])
        m.ring('Earthing sleeve', m.disk(0, 0, 3.11), m.disk(0, 0, 3), -20.5, -.5, m.brass, .015)
        m.ring('Lock escutcheon', g.rect(55, 55, 4.3), rim, -20.5, -.4, m.grey, .41)
        for sign in (-1, 1):
            m.screw(-22*sign, 21.8*sign, -.4, 1.73)
        m.box('Socket back', 55, 55, -22, -20.5, m.black, r=4.3)
    return 55, 55


def _obd(plug):
    """J1962 type A diagnostic tool and its recessed 2x8 dashboard jack."""
    import models as m
    import generate as g
    nose = [(-16.5, -8.4), (16.5, -8.4), (17.4, -7.55), (19.5, 7.34),
            (18.63, 8.4), (-18.63, 8.4), (-19.5, 7.34), (-17.4, -7.55)]
    insulator = [(x*.927, y*.842) for x, y in nose]
    pins = [(4*(i-3.5), y) for i in range(8) for y in (-4.3, 4.3)]
    if plug:
        m.ring('Diagnostic shroud', nose, insulator, 0, 14, m.black, .058)
        m.box('Continuous guide', 32.5, 1.61, .32, 14, m.black, r=.25, b=.12)
        for x, y in pins:
            m.box('Blade', 1.66, .75, .63, 14, m.steel, x, y, .07, .072)
        m.box('Shoulder', 41, 19.4, 14, 16.5, m.black, r=2, b=.51)
        m.box('Hood', 44.4, 23.4, 16.5, 47, m.blue, r=3.8, b=.84)
        m.box('Housing seam', 43.4, 22.2, 47, 47.6, m.black, r=3.25)
        _loft('Adapter cap', [(47.6, g.rect(44.4, 23.4, 3.8)),
                              (51, g.rect(44.4, 23.4, 3.8)),
                              (56, g.rect(32, 19.5, 3.8))], m.blue, .58)
        for side in (-1, 1):
            m.screw(12*side, 0, 56, 1.87)
        _boot(7.82, 56, SPECS['OBD2'].end, m.black)
    else:
        holes = [g.transform(g.rect(2.1, 1.46, .22), x, y) for x, y in pins]
        m.prism_with_holes('Connector block', [(x*.99, y*.976) for x, y in insulator],
                           holes+[g.rect(32.98, 2.1, .32)], -14.5, -.76, m.grey, .035)
        for x, y in pins:
            m.box('Jack spring', 1.8, .21, -14.5, -1.45, m.steel, x, y+.584, b=.04)
        m.ring('Dashboard rim', g.rect(44, 23, 2.3), g.port(nose, .14), -14.5, 0, m.black, .067)
        for side in (-1, 1):
            m.box('Mounting lug', 6, 14, -14.5, -1, m.black, 25*side, 0, 1, .23)
            m.screw(25*side, 0, -1, 1.85)
        m.box('Mounting base', 56, 23, -16, -14.5, m.black, r=2)
    return 56, 23


def _type2_profile(delta, y):
    # Flat at the top and circular below. Preserve indexing across sections
    # so the four locking windows can be modelled as open sectors in the shell.
    radius = 27.5+delta
    angle = asin((20+delta)/radius)
    profile = []
    for i in range(73):
        a = pi-angle+(pi+2*angle)*i/72
        profile.append((radius*cos(a), y+radius*sin(a)))
    return profile+[(4.4, 20+delta+y), (-4.4, 20+delta+y)]


def _ev_layout(kind):
    """Return shroud sections and their contact maps (x, y, sleeve R, pin R).

    Charging cables carry sockets within a male shroud, except on GB/T AC.
    CCS uses the Combo 2 interface, retaining only PE, CP and PP above DC.
    """
    import models as m
    import generate as g
    if kind == 'EV-J1772':
        poles = [(x, 7.2, 4.84, 2.93) for x in (-8.5, 8.5)]+[(0, -10.3, 4.84, 2.93)]
        poles += [(x, -5.2, 2.82, 1.38) for x in (-11, 11)]
        key = [(-pi/2, .18, 1.65)]
        return 29, (69, 69), [(_keyed(21.5, key), m.disk(0, 0, 18.64, 72), poles)]
    if kind == 'EV-CHAdeMO':
        poles = [(x, 0, 11.4, 5.33) for x in (-14.55, 14.55)]
        # Two recessed low-current clusters between the large DC barrels.
        for group in (-18, 18):
            poles.extend((x, group+y, 2.74, 1.17) for x in (-3.4, 3.4) for y in (-3.4, 3.4))
        key = [(pi/2, .122, -1.68)]
        return 34, (94, 94), [(_keyed(35, key), m.disk(0, 0, 31.72, 80), poles)]
    combo = kind == 'EV-CCS'
    # The midpoint of the complete stacked CCS mouth is the datum, not the
    # centre of the upper AC half. Its limits at first contact are +/-40.2.
    y = 20.2 if combo else 0
    poles = [(x, y+11.92, 3.57, 1.4) for x in (-7.6, 7.6)]
    poles.append((0, y, 5.62, 2.92))
    if not combo:
        poles.extend((x, y, 5.62, 2.92) for x in (-15.2, 15.2))
        poles.extend((x, y-13.1, 5.62, 2.92) for x in (-7.6, 7.6))
    groups = [(_type2_profile(0, y), _type2_profile(-2.74, y), poles)]
    if combo:
        groups.append((g.transform(g.rect(64, 32.2, 15.5), 0, -24.1),
                       g.transform(g.rect(58.5, 26.7, 12.75), 0, -24.1),
                       [(x, -24.1, 10.27, 6) for x in (-13.6, 13.6)]))
    return 31, (88, 105) if combo else (78, 78), groups


def _ev_guard(kind, outer, inner, depth, windows):
    import models as m
    color = m.steel if kind == 'EV-J1772' else m.grey if kind == 'EV-CCS' else m.black
    if windows:
        m.ring('Entry band', outer, inner, 0, 6, color, .077)
        # Continuous wall parts at the left, bottom, right and flat latch holes.
        for lo, hi in ((0, 10), (14, 34), (38, 58), (62, 73), (74, 75)):
            ids = [i % len(outer) for i in range(lo, hi+1)]
            part = [outer[i] for i in ids]+[inner[i] for i in reversed(ids)]
            m.make('Window jamb', part, 6, 11.5, color, .065)
        m.ring('Charge sleeve', outer, inner, 11.5, depth, color, .11)
    else:
        sleeve = m.ring('Charge sleeve', outer, inner, 0, depth, color, .08)
        if kind == 'EV-CHAdeMO':
            # Floor of the single axial groove at +Y.
            m.cue(sleeve, 'Guide groove', [(x, outer[1][1], z) for x in (-3, 3)
                                           for z in (2, 12, 23)])


def _j1772_latch():
    """Release linkage over the guard, with the hook opposite the lower key."""
    import models as m
    from mathutils import Matrix
    # Extrude the YZ profile along X. The heel sits against the front of
    # the guard at z=29, clear of the separate grip and thumb pad.
    profile = [(24.8, 5), (29.6, 5), (29.6, 27), (28.4, 29),
               (24.5, 29), (24.5, 26.8), (26.9, 24.8), (26.9, 10), (24.8, 9)]
    hook = m.make('Latch hook', profile, -4.6, 4.6, m.steel, .52)
    hook.data.transform(Matrix(((0, 0, 1, 0), (1, 0, 0, 0), (0, 1, 0, 0), (0, 0, 0, 1))))
    m.cue(hook, 'Latch hook', [(x, 29.6, z) for x in (-3.6, 3.6) for z in (7, 16, 25)])


def _ev_contacts(kind, plug, inner, poles, depth):
    import models as m
    gbt = kind == 'EV-GBT'
    chademo = kind == 'EV-CHAdeMO'
    # Reverse GB/T contact polarity in the same XY map, without reversing
    # mating direction or putting the vehicle side above the contact plane.
    if plug == gbt:
        face = inner if plug else [(x*.99, y) for x, y in inner]
        if not plug:
            # Contract towards this insert's centre, not the origin of the
            # complete connector (important for the lower half of Combo 2).
            y0 = (max(y for x, y in inner)+min(y for x, y in inner))*.5
            face = [(x*.986, y0+(y-y0)*.983) for x, y in inner]
        holes = [m.disk(x, y, r+.27, 32) for x, y, r, _ in poles]
        a, b = (0, depth-1.45) if plug else (-depth, -.78)
        m.prism_with_holes('Charge dielectric', face, holes, a, b, m.black if plug else m.grey, .077)
        for x, y, r, pin in poles:
            a, b = (3.8, depth-1.45) if plug else (-depth, -3.62)
            m.make('Power pin' if pin > 2 else 'Pilot pin', m.disk(x, y, pin, 28), a, b, m.steel, pin*.22)
            if chademo and pin > 2:
                m.ring('Orange seal', m.disk(x, y, r+1.67), m.disk(x, y, r+.32), -.78, -.27, m.orange, .11)
    else:
        for x, y, r, pin in poles:
            a, b = (2.1, depth-1.45) if plug else (-depth, -.83)
            mat = m.coolwhite if chademo and pin > 2 else m.grey if plug else m.black
            m.ring('Insulated tower', m.disk(x, y, r, 32), m.disk(x, y, pin+.95, 28), a, b, mat, .17)
            m.ring('Contact spring', m.disk(x, y, pin+.95, 28), m.disk(x, y, pin+.27, 28),
                   a+(1 if plug else 0), b-(0 if plug else 1), m.brass, .08)
            if chademo and pin > 2:
                m.ring('Split cover', m.disk(x, y, r-.6), m.disk(x, y, pin+1.8), .95, a, m.ivory, .21)
    if plug:
        m.make('Charge backstop', inner, depth-1.45, depth, m.green if kind == 'EV-J1772' else m.black)


def _ev_handle(kind, depth):
    """Axial lab handle behind a full-size nose. Clear both pads downstream."""
    import models as m
    import generate as g
    s = SPECS[kind]
    # Guard width, guard height, grip height and gland radius.
    width, height, h, gland = {
        'EV-J1772': (51.4, 52.6, 47, 11.9),
        'EV-Type2': (61.4, 61.8, 53, 12.46),
        'EV-GBT': (61.4, 61.8, 53, 12.46),
        'EV-CCS': (69, 89, 64, 16.9),
        'EV-CHAdeMO': (77, 77, 60, 16.9),
    }[kind]
    color = m.coolwhite if kind in ('EV-J1772', 'EV-Type2', 'EV-CHAdeMO') else m.grey
    collar = g.rect(width, height, min(width, height)/2-2.1)
    handle = g.rect(2*s.grip, h, s.grip-4)
    z, tail = s.grasp_z, s.end-27
    m.make('Impact guard', collar, depth, depth+4.5, m.black, .7)
    _loft('Grip transition', [(depth+4.5, collar), (z-1.3, handle)], color, .73)
    m.make('Hood', handle, z-1.3, z+22, color, .87)
    m.make('Seal band', [(x*.985, y*.985) for x, y in handle], z+22, z+23.6, m.black, .28)
    _loft('Handle', [(z+23.6, handle), (tail-15, g.rect(1.85*s.grip, h*.88, s.grip*.75)),
                     (tail, g.rect(gland*2.25, gland*2.25, gland))], m.black, .86)
    if kind in ('EV-J1772', 'EV-GBT', 'EV-CHAdeMO'):
        lever = m.box('Release lever', 13.4, 5.6, z+5.5, z+33, m.steel, y=h/2+.32, r=2.1, b=.77)
        if kind == 'EV-J1772':
            _j1772_latch()
        if kind == 'EV-CHAdeMO':
            m.cue(lever, 'Release lever', [(x, h/2+3.12, z+dz) for x in (-4, 4)
                                            for dz in (7, 10, 14)])
        m.box('Thumb pad', 14.8, 3, z+16, z+35, m.black, y=h/2+4.2, r=1.24, b=.67)
        for j in range(5):
            m.box('Button rib', 12, .8, z+18+3*j, z+19+3*j, m.grey, y=h/2+5.92, b=.25)
    m.make('Cable gland', m.disk(0, 0, gland*1.08, 48), tail, tail+6, color, .56)
    _boot(gland, tail+6, s.end, m.black)


def _ev(kind, plug):
    import models as m
    import generate as g
    depth, size, groups = _ev_layout(kind)
    if plug:
        for i, (outer, inner, poles) in enumerate(groups):
            _ev_guard(kind, outer, inner, depth, i == 0 and kind in ('EV-Type2', 'EV-CCS'))
            _ev_contacts(kind, True, inner, poles, depth)
        _ev_handle(kind, depth)
    else:
        w, h = size
        bolts = [(x*(w/2-8.1), y*(h/2-8.1)) for x in (-1, 1) for y in (-1, 1)]
        bores = [g.port(p, .164) for p, _, _ in groups]
        if kind == 'EV-J1772':
            # Flush wear plate around the opening for the release hook.
            seat = g.transform(g.rect(14.2, 8.9, 1.1), 0, 27.25)
            slot = g.transform(g.rect(10.8, 6.8, .6), 0, 27.4)
            bores.append(seat)
            strike = m.ring('Latch strike', seat, slot, -depth, 0, m.steel, .17)
            m.cue(strike, 'Latch strike', [(x, y, 0) for x in (-6.2, 6.2)
                                           for y in (23.5, 27, 31)])
        elif kind == 'EV-CHAdeMO':
            # A separate key insert seats in the fascia. Its nose follows the
            # offset groove exactly and its root stays outside the cable sleeve.
            a, b, c, d = bores[0][:4]
            seat = [a, (6.2, 42), (-6.2, 42), d]
            bores[0][:4] = seat
            hole = m.disk(0, 38.6, 2.37)
            guide = m.prism_with_holes('Inlet guide', seat+[c, b], [hole], -depth, 0, m.grey, .21)
            m.make('Guide screw seat', hole, -depth, -1.1, m.black)
            m.screw(0, 38.6, -1.1, 2.1)
            m.cue(guide, 'Inlet guide', [(x, y, 0) for x in (-3.4, 3.4)
                                         for y in (35.9, 38.5, 41.4)])
        else:
            # The D-shaped upper opening has a straight guide wall. Seat it
            # in the fascia as a full-depth insert, flush at first contact.
            # The last two vertices of _type2_profile subdivide the flat.
            left, right = bores[0][0], bores[0][-3]
            top = left[1]
            seat = [(right[0], top+3.4), (right[0]-1.1, top+4.5),
                    (left[0]+1.1, top+4.5), (left[0], top+3.4)]
            bores[0][-2:] = seat
            guide = m.make('Flat guide insert', [left, right, *seat], -depth, 0, m.grey, .13)
            m.cue(guide, 'Flat guide insert', [(x, top+dy, 0) for x in (-17, -7, 7, 17)
                                               for dy in (.32, 3.8)])
        fascia = g.rect(w-3.6, h-3.6, 6.2)
        m.prism_with_holes('Vehicle inlet', fascia, bores+[m.disk(x, y, 3.54) for x, y in bolts],
                           -depth, 0, m.black, .071)
        for x, y in bolts:
            m.make('Bolt well', m.disk(x, y, 3.54), -depth, -1.5, m.grey)
            m.screw(x, y, -1.5, 2.97)
        for _, inner, poles in groups:
            _ev_contacts(kind, False, inner, poles, depth)
        m.ring('Inlet gasket', g.rect(w, h, 8), fascia, -depth, -.45, m.grey, .33)
        m.box('Bus housing', w, h, -depth-2.5, -depth, m.black, r=8)
    return size


def build(kind, plug):
    if kind in ('M8', 'M12'):
        return _sensor(kind, plug)
    if kind == 'GX16':
        return _gx16(plug)
    if kind == 'MIL5015':
        return _mil(plug)
    if kind == 'SpeakON':
        return _speakon(plug)
    if kind in ('Europlug', 'Type-L', 'Type-N'):
        return _flat_ac(kind, plug)
    if kind in ('Type-E', 'Type-D', 'Type-H', 'Type-K'):
        return _national(kind, plug)
    if kind == 'NEMA-L21':
        return _twist(plug)
    if kind == 'OBD2':
        return _obd(plug)
    if kind.startswith('EV-'):
        return _ev(kind, plug)
    raise KeyError(kind)

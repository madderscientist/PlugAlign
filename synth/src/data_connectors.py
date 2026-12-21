"""Data, video and optical patch leads. All dimensions in the mating frame, mm.

Keep the registry free of Blender imports so recipe and split audits work offline.
The dimensions describe the photographed variants, not machining tolerances.
"""
from math import acos, cos, pi, sin
from connector_spec import Spec


SPECS = {
    'USB-B':       Spec('USB_B', 6.6, 14.3, 33, 'usb_hub din_panel audio_panel', 11.8),
    'Micro-USB':   Spec('Micro_USB', 5.1, 7.6, 23, 'handheld usb_hub pcb', 5.6),
    'Mini-USB':    Spec('Mini_USB', 5.7, 9, 26, 'handheld din_panel pcb', 6.6),
    'USB3-MicroB': Spec('USB3_Micro_B', 8.2, 8, 26, 'handheld usb_hub pcb', 6.4),
    'DVI':         Spec('DVI', 13.4, 19.8, 42, 'pc rack extension', 14),
    'Mini-DP':     Spec('Mini_DP', 5.7, 9.8, 27, 'pc extension', 7.6),
    'Mini-HDMI':   Spec('Mini_Micro_HDMI', 6.9, 9.6, 29, 'handheld pcb extension', 7.2),
    # Equivalent contacts on both faces; the 180 degree period contains [-45,45].
    'Lightning':   Spec('Lightning', 4.55, 9.4, 26, 'handheld', 5.2, symmetry=2),
    'RJ11':        Spec('RJ11_Modular', 5.65, 15.4, 29.5, 'wall extension din_panel', 8.5),
    'TOSLINK':     Spec('TOSLINK', 5.35, 9.3, 29, 'audio_panel pc rack'),
    'Mini-DIN':    Spec('Mini_DIN_PS2', 6.2, 9.8, 31, 'pc extension'),
    'S-Video':     Spec('Mini_DIN_PS2', 6.2, 9.8, 31, 'pc rack extension'),
    'LC-Duplex':   Spec('LC_SC_ST_MPO_Fiber', 6.2, 12.8, 42, 'rack extension', 7.8),
    'SC-Fiber':    Spec('LC_SC_ST_MPO_Fiber', 4.9, 13.3, 35, 'rack wall extension', 9.4),
    'ST-Fiber':    Spec('LC_SC_ST_MPO_Fiber', 5, 12.3, 33, 'rack extension'),
    'MPO':         Spec('LC_SC_ST_MPO_Fiber', 6.3, 9.4, 34, 'rack extension', 7.7),
    'FireWire':    Spec('FireWire_1394', 7.25, 9.7, 29, 'pc extension', 9.2),
    'SCART':       Spec('SCART', 23.4, 12, 43, 'audio_panel extension', 16.4),
    'SD':          Spec('SD_MicroSD', 12, 13, None, 'pc pcb'),
    'MicroSD':     Spec('SD_MicroSD', 5.5, 10, None, 'handheld pcb'),
    'FC-Fiber':    Spec('FC_E2000_Fiber', 5.3, 12.5, 34, 'rack extension'),
    'E2000':       Spec('FC_E2000_Fiber', 4.25, 12.25, 38, 'rack extension', 8.7),
    'USB3-B':      Spec('USB_B', 7, 14.7, 35, 'usb_hub din_panel', 14.4),
    'Micro-HDMI':  Spec('Mini_Micro_HDMI', 4.7, 7.9, 24, 'handheld pcb', 5.5),
}


def _hood(m, kind, front, skin, *, smooth=False, relief=6):
    """Moulded shell with a continuous, unobstructed finger land on both axes."""
    s = SPECS[kind]
    w, h = 2*s.grip, s.thickness
    end = s.end - relief
    fillet = h*(.38 if smooth else .21)
    if not smooth:
        m.box('Cable collar', w-.5, h-.5, front, front+.68, skin, r=fillet, b=.15)
        front += .68
    m.box('Overmould', w, h, front, end, skin, r=fillet, b=.43 if smooth else .56)
    if smooth:
        m.make('Soft cable transition', m.disk(0, 0, h*.37), end, s.end, skin, .19)
    else:
        for j in range(5):
            z = end + j*relief/5
            m.make('Flex ring', m.disk(0, 0, h*(.42-.035*j)), z, z+relief/5, skin, .15)


def _face(m, g, size, opening, depth, mat, radius=.75):
    """Flat support around a real through aperture, black rear wall at depth."""
    outer = g.rect(*size, radius)
    surround = m.ring('Socket surround', outer, opening, -depth, 0, mat, .028)
    m.make('Socket back', outer, -depth-.6, -depth, m.black, .09)
    return surround


def _to_xz(obj):
    """Bake an exact quarter turn; devices.place owns matrix_world."""
    from mathutils import Matrix
    obj.data.transform(Matrix(((1,0,0,0),(0,0,-1,0),(0,1,0,0),(0,0,0,1))))


def _broad_face(m, g, name, w, z0, z1, y0, y1, mat, holes=(), r=0):
    """Punch a sheet in XZ."""
    plate = g.transform(g.rect(w, z1-z0, r), 0, (z0+z1)/2)
    obj = m.prism_with_holes(name, plate, holes, -y1, -y0, mat, .016)
    _to_xz(obj)


def _shield(m, g, outer, inner, length, metal, punches):
    # The flat upper leaf of these pressed shields has real retention windows.
    # Both profiles run CCW from the top left corner to the top right corner.
    if not punches:
        m.ring('Drawn shield', outer, inner, 0, length, metal, .023)
        return
    y0, y1 = inner[0][1], outer[0][1]
    trough = [(outer[0][0], y0), *outer[1:-1], (outer[-1][0], y0), *reversed(inner)]
    m.make('Shield fold', trough, 0, length, metal, .018)
    holes = [g.transform(g.rect(w, h, .07), x, z) for x, z, w, h in punches]
    _broad_face(m, g, 'Shield lock windows', outer[-1][0]-outer[0][0],
                0, length, y0, y1, metal, holes)


def _data(m, g, kind, plug):
    """Matched B shells and miniature display connectors.

    Each channel is (x, y, width, height, (bottom pins, top pins), pitch).
    The same list drives springs, tongue and cutouts.
    """
    metal, core, skin = m.steel, m.black, m.black
    punches, vents = [], []
    if kind == 'USB-B':
        # USB 2.0 printer plug: two chamfers and two opposed pairs of contacts.
        size, length, depth = (12, 11), 11.8, 9
        p = [(-2.44,3.625),(-4,2.065),(-4,-3.625),(4,-3.625),(4,2.065),(2.44,3.625)]
        q = [(x*.94, y*.934) for x, y in p]
        channels = [(0, 0, 5.82, 3.55, (2,2), 2.5)]
        core, skin = m.ivory, m.grey
    elif kind == 'USB3-B':
        # USB-IF 3.0 Appendix A.3. The added five-contact bay sits above
        # the original four, centred on the 8 x 10.44 mm overall envelope.
        size, length, depth = (12.7, 14.5), 11.8, 9.4
        p = [(-3.28,5.22),(-3.28,1.95),(-4,1.23),(-4,-5.22),
             (4,-5.22),(4,1.23),(3.28,1.95),(3.28,5.22)]
        q = [(x*.935,y*.955) for x,y in p]
        channels = [(0, -1.75, 5.82, 3.55, (2,2), 2.5), (0, 3.79, 5.76, 1.84, (0,5), 1)]
        vents = [g.transform(g.rect(.52,1.31,.13), i, 1.64) for i in range(-2,3)]
        core = m.blue
    elif kind == 'Mini-USB':
        # Stepped flanks distinguish Mini-B from the much thinner Micro-B.
        size, length, depth = (10.1, 5.5), 6.9, 5.8
        p = [(-3.4,1.5),(-3.4,.38),(-2.92,-.1),(-2.92,-1.5),
             (2.92,-1.5),(2.92,-.1),(3.4,.38),(3.4,1.5)]
        q = [(x*.938, y*.87) for x, y in p]
        channels = [(0, 0, 4.5, 1.42, (0,5), .8)]
        punches = [(0, 2.85, 2.52, .92)]
    elif kind in ('Micro-USB', 'USB3-MicroB'):
        # USB-IF CabConn20, Micro-B: 6.85 x 1.80 shell, 4.75 latch spacing.
        size, length, depth = (9.2, 4.3), 5.65, 5.3
        x0 = 0
        p = [(-3.425,.9),(-3.425,-.13),(-2.65,-.9),(2.65,-.9),(3.425,-.13),(3.425,.9)]
        q = [(x*.948, y*.82) for x, y in p]
        if kind == 'USB3-MicroB':
            # One stamped shield bridges the legacy and SuperSpeed channels.
            size, x0, core = (15, 4.6), 2.7, m.blue
            p = [(-6.125,.9),(-6.125,-.9),(-1.80,-.9),(-1.80,.37),
                 (-.725,.37),(-.725,-.13),(.05,-.9),(5.35,-.9),(6.125,-.13),(6.125,.9)]
            q = [(-5.96,.74),(-5.96,-.74),(-1.96,-.74),(-1.96,.53),
                 (-.56,.53),(-.56,-.06),(.12,-.74),(5.28,-.74),(5.96,-.06),(5.96,.74)]
        channels = [(x0, 0, 4.28, .92, (5,0), .65)]
        if x0:
            channels.append((-3.96, 0, 3.55, .92, (5,0), .65))
        punches = [(x0+x, 2.1, .52, 1.85) for x in (-2.375, 2.375)]
    elif kind == 'Mini-DP':
        # Reference diagram: 7.50 x 4.60, 1.40 mm receptacle tongue.
        size, length, depth = (10.6, 7.3), 7.5, 7
        p = [(-3.75,2.3),(-3.75,-1.28),(-2.73,-2.3),(2.73,-2.3),(3.75,-1.28),(3.75,2.3)]
        q = [(x*.945, y*.91) for x, y in p]
        channels = [(0, 0, 6.02, 1.66, (10,10), .5)]
        skin = m.coolwhite
    elif kind == 'Micro-HDMI':
        # Type D uses two staggered rows, unlike the single row of Type C.
        size, length, depth = (8.74, 4.74), 5.85, 5.64
        p = [(-2.915,1.1),(-2.915,-.23),(-2.09,-1.1),
             (2.09,-1.1),(2.915,-.23),(2.915,1.1)]
        q = [(x*.94,y*.85) for x,y in p]
        channels = [(0, 0, 4.42, .91, (10,9), .4)]
        punches = [(x, 2.13, .85, .57) for x in (-1.52,1.52)]
        skin = m.coolwhite
    elif kind == 'Mini-HDMI':  # Type C, 19 in one row, 0.40 mm centres.
        size, length, depth = (13.4, 5.3), 7.35, 7.2
        p = [(-5.21,1.21),(-5.21,-.24),(-4.24,-1.21),(4.24,-1.21),(5.21,-.24),(5.21,1.21)]
        q = [(x*.96, y*.82) for x, y in p]
        channels = [(0, 0, 8.50, 1.08, (0,19), .40)]
        punches = [(x, 2.7, 1.42, .64) for x in (-2.95, 2.95)]
        metal = m.brass
    else:
        raise KeyError(kind)

    if plug:
        _shield(m, g, p, q, length, metal, punches)
        # Inset the insert at the re-entrant corners of both stepped shields;
        # the bend radius of folded sheet would otherwise clip the moulding.
        if punches or kind=='USB3-B':
            q = [(2*x-u,2*y-v) for (x,y),(u,v) in zip(q,g.port(q,.012))]
        holes = [g.transform(g.rect(w, h, .12), x, y) for x, y, w, h, *_ in channels]
        m.prism_with_holes('Contact carrier', q, holes+vents, .21, length, core, .026)
        if kind in ('Micro-USB', 'USB3-MicroB'):
            for x, z, _, _ in punches:
                m.box('Captive spring tang', .39, .24, z-.18, z+.88, metal, x, q[0][1]+.12, b=.042)
        _hood(m, kind, length, skin, smooth=kind=='Mini-DP', relief=5.1)
    else:
        opening, rim = g.port(p, .095), g.port(p, .53)
        _face(m, g, size, rim, depth, m.black)
        m.ring('Socket shield lip', rim, opening, -depth, 0, m.steel, .024)
        for x, y, w, h, *_ in channels:
            m.box('Socket tongue', w-.22, h-.26, -depth, -.48, core, x, y, r=.115, b=.044)
    for x, cy, _, h, counts, pitch in channels:
        for side,n in zip((-1,1),counts):
            y = cy + side*(h/2-(.030 if plug else .100))
            for j in range(n):
                cx = x + pitch*(j-(n-1)/2)
                z, t = (.45, length) if plug else (-depth, -.7)
                m.box('Gold spring', min(.74, pitch*.45), .060, z, t, m.brass, cx, y, b=.014)
    return size


def _side_strips(m, name, profile, z, t, buildup, mat):
    """Conform the catches to the rounded profile on the two narrow sides."""
    edge = profile[-2:] + profile[:2]
    path = [(x+buildup,y) for x,y in edge] + edge[::-1]
    if buildup < 0:
        path.reverse()
    for s in (-1,1):
        m.make(name, [(s*x,s*y) for x,y in path], z, t, mat, .006)


def _lightning(m, g, plug):
    size = (9.5, 4.2)
    if plug:
        m.box('Stainless paddle', 6.7, 1.45, 0, 6.8, m.steel, r=.69, b=.11)
        pads = [g.transform(g.rect(.393, 1.83, .17), (i-3.5)*.61, 1.74) for i in range(8)]
        for s in (-1, 1):
            y0, y1 = sorted((s*.725, s*.752))
            _broad_face(m, g, 'Reversible inlay', 5.16, .49, 3, y0, y1, m.coolwhite, pads, .39)
            for pad in pads:
                _to_xz(m.make('Flush contact', pad, -y1, -y0, m.brass, .009))
        _side_strips(m, 'Latch detent', g.rect(6.7,1.45,.69), 2.34, 3.92, .018, m.grey)
        _hood(m, 'Lightning', 6.8, m.coolwhite, smooth=True)
    else:
        _face(m, g, size, g.rect(7.89, 2.62, 1.28), 7, m.grey, 1.74)
        m.ring('Polished inlet', g.rect(7.89, 2.62, 1.28), g.rect(6.95, 1.75, .85),
               -7, 0, m.steel, .045)
        for i in range(8):
            m.box('Leaf contact', .32, .12, -6.9, -1.24, m.brass, (i-3.5)*.61, -.815, b=.028)
        _side_strips(m, 'Side latch', g.rect(6.95,1.75,.85), -5.9, -1.7, -.041, m.steel)
    return size


def _dvi(m, g, plug):
    # Dual-link DVI-D: 24 rectangular pins, horizontal polarising blade and
    # two captive thumbscrews. The datum is the shell centre, not the pin array.
    size = (38.6, 13)
    shell = g.rect(24.1, 7.95, 1.24)
    holes = [((i-5)*1.905, j*1.905, .52, .42) for i in range(8) for j in (-1,0,1)]
    holes.append((8.35, 0, 3.42, .52))
    if plug:
        m.ring('DVI drawn shell', shell, g.rect(23.52, 7.37, .96), 0, 6.25, m.brass, .052)
        m.box('Contact block', 23.52, 7.37, 5.53, 6.25, m.black, r=.96, b=.087)
        for x, y, w, h in holes:
            m.box('DVI contact', w, h, .44, 5.53, m.brass, x, y, b=.105)
        m.box('Shield flange', *size, 6.25, 7.3, m.steel, r=1.48, b=.18)
        _hood(m, 'DVI', 7.3, m.black, relief=8)
        for x in (-16.25, 16.25):
            m.make('Jackscrew', m.disk(x, 0, 1.15), 3.08, 6.25, m.steel, .096)
            m.make('Retainer', m.disk(x, 0, 1.56), 7.3, 8.9, m.steel, .08)
            knurl = [(x+r*cos(i*pi/24), r*sin(i*pi/24))
                     for i in range(48) for r in [2.53 if i%2 else 2.74]]
            m.make('Fluted thumbscrew', knurl, 8.9, 18.7, m.black, .057)
    else:
        m.ring('DVI receptacle', g.rect(26, 9.92, 2.18), g.rect(24.38, 8.23, 1.38),
               -6.5, 0, m.steel, .051)
        paths = [g.transform(g.rect(w+.43, h+.43, .08), x, y) for x, y, w, h in holes]
        m.prism_with_holes('DVI socket insert', g.rect(23.25, 7.1, .9), paths,
                           -6.5, -.42, m.coolwhite, .041)
        m.box('Connector backing', *size, -7.5, -6.5, m.black, r=1.53, b=.17)
        for x in (-16.25, 16.25):
            m.ring('Screwlock', m.disk(x, 0, 2.63, 6), m.disk(x, 0, 1.38, 28),
                   -6.5, -.12, m.steel, .098)
    return size


def _spring(m, name, x, width, yz, mat):
    """A latch with a sloping profile, extruded along the X axis."""
    from mathutils import Matrix
    leaf = m.make(name, yz, x-width/2, x+width/2, mat, .052)
    leaf.data.transform(Matrix(((0,0,1,0),(1,0,0,0),(0,1,0,0),(0,0,0,1))))


def _rj11(m, g, plug):
    # 6P4C. Leave the outside two positions empty in the clear contact comb.
    size = (14.4, 13.3)
    if plug:
        clear = g.mat('Clear telephone plug', (.73,.80,.86), 0, .17)
        clear.node_tree.nodes.get('Principled BSDF').inputs['Transmission Weight'].default_value = .76
        ways = [m.disk((i-1.5)*1.02,-1.91,.437,16) for i in range(4)]
        m.prism_with_holes('Modular housing', g.transform(g.rect(9.65,5.85,.26),0,.375),
                           ways, 0, 13.6, clear, .065)
        for s in (-1,1):
            m.box('Contact shoulder', 1.5, .75, 0, 6.1, clear, 4.075*s, -2.925, .16)
        for i in range(5):
            m.box('Comb tooth', .36, .75, 0, 6.1, clear, (i-2)*1.02, -2.925, b=.055)
        m.box('Crimp saddle', 9.65, .75, 6.1, 13.6, clear, y=-2.925, r=.18)
        for i, mat in enumerate((m.black, m.red, m.green, m.yellow)):
            x = (i-1.5)*1.02
            m.box('IDC blade', .47, .74, .27, 5.8, m.brass, x, -2.92, b=.097)
            m.make('Insulated conductor', m.disk(x,-1.91,.437,16), 2.1, 13.6, mat, .045)
        _spring(m, 'Release spring', 0, 3.62,
                [(3.30,1.8),(4.18,1.8),(4.18,3.5),(5.19,12.92),(4.6,12.92),(3.30,4)], clear)
        _hood(m, 'RJ11', 13.6, m.ivory, relief=5.2)
    else:
        p = [(-4.94,-3.45),(4.94,-3.45),(4.94,3.42),(2.08,3.42),
             (2.08,5.48),(-2.08,5.48),(-2.08,3.42),(-4.94,3.42)]
        _face(m, g, size, p, 11, m.ivory, 1.1)
        for i in range(4):
            m.box('Telephone spring', .48, .125, -11, -1.7, m.brass,
                  (i-1.5)*1.02, -3.3875, b=.048)
    return size


def _round_grip(m, kind, front, skin, boot, relief, knurl=False):
    """Uninterrupted cylindrical lands flank the textured finger band."""
    spec = SPECS[kind]
    r, z, end = spec.grip, spec.grasp_z, spec.end-relief
    m.make('Ferrule', m.disk(0,0,r,64), front, z+1.41, skin, .18)
    if knurl:
        p = [(rad*cos(i*pi/48),rad*sin(i*pi/48))
             for i in range(96) for rad in [r if i%2==0 else r-.22]]
        m.make('Fluted grip', p, z+1.41, end-1.19, skin, .035)
    else:
        m.make('Barrel', m.disk(0,0,r-.04,64), z+1.41, end-1.19, skin, .12)
    m.make('Grip shoulder', m.disk(0,0,r,64), end-1.19, end, skin, .14)
    for j in range(6):
        a = end + j*relief/6
        m.make('Strain relief', m.disk(0,0,r*(.72-.072*j)), a, a+relief/6, boot, .17)


def _toslink(m, g, plug):
    # Optical lead with a gold sleeve and the two chamfered corners of a
    # shrouded F05 nose. The collar is circular; the *interface* is polarised.
    size = (12.8, 12)
    p = [(-2.94,-2.86),(2.94,-2.86),(2.94,1.59),(1.67,2.86),
         (.59,2.86),(.59,3.27),(-.59,3.27),(-.59,2.86),(-1.67,2.86),(-2.94,1.59)]
    if plug:
        guide = m.ring('Polarised guide', p, m.disk(0,0,2.18), 0, 6.45, m.black, .064)
        m.cue(guide, 'F05 guide rib', [(x,3.27,z) for x in (-.47,.47) for z in (.45,2.32,4.2)])
        m.ring('Optical nose', m.disk(0,0,1.25), m.disk(0,0,.56), 0, 6.45, m.brass, .052)
        m.make('Light pipe', m.disk(0,0,.56), .075, 6.45, m.white, .04)
        m.make('Optical collar', m.disk(0,0,4.26), 6.45, 7.82, m.black, .18)
        _round_grip(m, 'TOSLINK', 7.82, m.black, m.black, 9.5, True)
    else:
        face = _face(m, g, size, g.port(p,.095), 7.4, m.grey, 1.07)
        m.cue(face, 'F05 guide slot', [(s*x,y,0) for s in (-1,1)
                                      for x,y in ((.8,3.06),(.8,3.45),(.45,3.5))])
        for side, sign in (('left',-1), ('right',1)):
            # The two bevels flank the rib at +Y. Sample the sloping edges
            # of the aperture, including views with the centre slot covered.
            m.cue(face, side+' F05 chamfer', [(sign*(x+d),4.82-x+d,0)
                                             for x in (1.84,2.38,2.92) for d in (0,.38)])
        m.ring('Optical barrel', m.disk(0,0,2.02), m.disk(0,0,1.37), -7.4, -.6, m.grey)
        m.make('Transmitter', m.disk(0,0,1.27), -7.4, -6.59, m.red, .086)
    return size


def _mini_din(m, g, kind, plug):
    # Six-pin mouse/keyboard and four-pin Y/C variants share the outer shell.
    size = (14.3, 14.3)
    ps2 = kind == 'Mini-DIN'
    colour = m.green if ps2 else m.black
    pins = [(s*x,y) for s in (-1,1) for x,y in
            ([(1.3,2.54),(2.54,.38),(2,-1.9)] if ps2 else [(1.8,1.98),(2.35,-.38)])]
    key_y = -1.4 if ps2 else -2.15
    if plug:
        m.ring('Mini DIN shroud', m.disk(0,0,4.75,64), _keyed_circle(4.46,.52,3.905),
               0, 6.46, m.steel, .045)
        m.make('Pin bed', m.disk(0,0,4.75,64), 6.46, 7.2, m.black, .085)
        for x, y in pins:
            m.make('Miniature pin', m.disk(x,y,.35,20), .53, 6.46, m.brass, .143)
        m.box('Polariser', 1.84, 1.05, .32, 6.46, m.black, y=key_y, r=.16, b=.09)
        _round_grip(m, kind, 7.2, colour, colour, 10.4)
    else:
        # The grounding sleeve engages a matching anti-rotation pocket in
        # the moulding. Its tang stays exposed when the plug covers the pins.
        seat = _keyed_circle(5.56,1.1,6.55)
        _face(m, g, size, seat, 7.6, colour, 1.7)
        strap = m.ring('Ground strap', seat, m.disk(0,0,4.86,64), -7.6, 0, m.steel, .043)
        m.cue(strap, 'ground sleeve tang', [(x,y,0) for x in (-.94,0,.94) for y in (5.66,6.43)])
        insert = m.disk(0,0,4.21,64)
        insert[14:19] = [(1.24,3.92),(.71,3.92),(.71,3.72),
                         (-.71,3.72),(-.71,3.92),(-1.24,3.92)]
        paths = [m.disk(x,y,.484,20) for x,y in pins]
        paths.append(g.transform(g.rect(2.11,1.32,.13), 0, key_y))
        core = m.prism_with_holes('Mini DIN insert', insert, paths, -7.6, -.48, colour, .047)
        m.cue(core, 'polariser socket', [(s*x,key_y+y,-.48) for s in (-1,1)
                                        for x,y in ((1.18,-.5),(1.18,.5),(.4,-.8),(.4,.8))])
    return size


def _ceramic(m, x, r, end):
    """Exposed zirconia ferrule. A small glass core reaches the same plane."""
    m.ring('Zirconia ferrule', m.disk(x,0,r), m.disk(x,0,.087,16), 0, end, m.coolwhite, .022)
    m.make('Silica', m.disk(x,0,.087,16), 0, end, m.grey, .009)


def _lc(m, g, plug):
    size = (15.1, 10.8)
    centres = (-3.125, 3.125)  # 6.25 mm duplex pitch, 1.25 mm ceramic ferrules.
    if plug:
        for x in centres:
            _ceramic(m, x, .625, 11.48)
            m.ring('LC terminus', g.transform(g.rect(4.48,4.42,.23), x),
                   m.disk(x,0,1.43), 2.35, 11.48, m.ivory, .069)
            _spring(m, 'LC release latch', x, 1.68,
                    [(2.21,3.4),(2.91,3.4),(2.91,5.8),(3.82,11.48),
                     (3.33,11.48),(2.21,6.2)], m.ivory)
            m.make('Crimp sleeve', m.disk(x,0,2.78), 20.7, 26.2, m.ivory, .22)
            for j in range(6):
                m.make('Flex rib', m.disk(x,0,2.67-j*.198), 26.2+j, 27.2+j, m.ivory, .14)
        m.box('Overmould', 12.4, 7.8, 11.48, 20.7, m.ivory, r=1.05, b=.26)
        # A duplex breakout lead merges into the single round jacket at the rear.
        from carriers import cable
        for x in centres:
            cable([(x,0,32.1),(x,0,33.4),(.45*x,0,38.55)], .89, m.orange)
        m.box('Duplex boot', 5.4, 3.9, 38.16, 42, m.ivory, r=1.85, b=.28)
    else:
        p = [(-2.34,-2.31),(2.34,-2.31),(2.34,2.31),(1,2.31),
             (1,4.07),(-1,4.07),(-1,2.31),(-2.34,2.31)]
        holes = [g.transform(p, x) for x in centres]
        m.prism_with_holes('LC duplex adapter', g.rect(*size,.62), holes, -10.6, 0, m.blue, .045)
        for x in centres:
            m.ring('LC centring sleeve', m.disk(x,0,1.26), m.disk(x,0,.68),
                   -10.6, 0, m.ivory, .017)
        m.box('Adapter backing', *size, -11.25, -10.6, m.black, r=.62)
    return size


def _keyed_adapter(m, g, size, opening, depth, mat, radius=.75):
    """Sample both shoulders and the end of the +Y notch on a square adapter."""
    face = _face(m, g, size, opening, depth, mat, radius)
    half, base = opening[3]
    top = opening[4][1]
    m.cue(face, 'Adapter notch', [(s*x,y,0) for s in (-1,1) for x,y in (
        (half+.16,base+.14), (half+.16,top-.09), (half-.38,top+.15))])


def _sc(m, g, plug):
    size = (13, 13.4)
    p = [(-3.54,-3.54),(3.54,-3.54),(3.54,3.54),(1.02,3.54),
         (1.02,4.33),(-1.02,4.33),(-1.02,3.54),(-3.54,3.54)]
    if plug:
        _ceramic(m, 0, 1.25, 10.48)
        barrel = m.ring('SC keyed barrel', p, m.disk(0,0,2.02), 3.46, 10.48, m.ivory, .084)
        m.cue(barrel, 'SC key', [(x,4.33,z) for x in (-.77,.77) for z in (3.8,6,8.5)])
        m.box('Release collar', 9.82, 9.61, 10.48, 11.9, m.ivory, r=.62, b=.18)
        m.box('Overmould', 9.8, 9.4, 11.9, 18.85, m.ivory, r=.63, b=.21)
        m.box('Release slider', 9.15, 9.4, 18.85, 24.2, m.ivory, r=.63, b=.12)
        for s in (-1,1):
            for j in range(6):
                m.box('Release serration', .325, 5.8, 19+j*.8, 19.37+j*.8,
                      m.ivory, s*4.7375, b=.062)
        m.make('Fibre strain relief', m.disk(0,0,3.38), 24.2, 29, m.ivory, .27)
        for j in range(5):
            m.make('Flex ring', m.disk(0,0,3.27-j*.39), 29+j*1.2, 30.2+j*1.2, m.ivory, .18)
    else:
        _keyed_adapter(m, g, size, g.port(p,.13), 9.6, m.ivory)
        m.ring('SC centring sleeve', m.disk(0,0,1.88), m.disk(0,0,1.32), -9.6, 0, m.steel, .023)
    return size


def _keyed_circle(radius, half, base):
    """Circular alignment post with the axial polarising keyway at +Y."""
    a = acos(half/radius)
    arc = [pi-a + i*(pi+2*a)/56 for i in range(57)]
    return [(radius*cos(t), radius*sin(t)) for t in arc] + [(half,base),(-half,base)]


def _st(m, g, plug):
    # The paired bayonet slots have twofold symmetry, the single spline does not.
    size = (15.6, 15.6)
    if plug:
        _ceramic(m, 0, 1.25, 10.84)
        m.box('ST polariser', .9, .92, 5.1, 10.84, m.black, y=2.72, b=.068)
        for s in (0,pi):
            for z, t, a, b in ((5.1,7.55,.263,pi-.263), (7.55,9,.78,pi-.263)):
                # Two open L-shaped tracks, not grooves drawn on the surface.
                p = [(r*cos(u),r*sin(u)) for r,indices in ((4.56, range(33)), (3.23, range(32,-1,-1)))
                     for i in indices for u in [s+a+(b-a)*i/32]]
                m.make('Bayonet slot', p, z, t, m.steel, .058)
        m.ring('Locking sleeve', m.disk(0,0,4.56), m.disk(0,0,3.23), 9, 10.84, m.steel, .04)
        m.make('Crimp collar', m.disk(0,0,4.56), 10.84, 11.23, m.steel, .068)
        _round_grip(m, 'ST-Fiber', 11.23, m.steel, m.black, 12, True)
    else:
        _face(m, g, size, m.disk(0,0,5.16), 10.4, m.steel, 1.8)
        stud = _keyed_circle(3.07,.61,2.08)
        post = m.ring('Bayonet stud', stud, m.disk(0,0,1.32), -10.4, 0, m.steel, .022)
        m.cue(post, 'ST spline slot', [(s*x,y,0) for s in (-1,1)
                                      for x,y in ((.78,2.83),(.78,2.22),(.36,1.94))])
        arc = [(x,y) for x,y in stud if x > 0 and abs(y) < .65]
        lug = [(4.73,arc[0][1]),(4.73,arc[-1][1])] + arc[::-1]
        for s in (-1,1):
            m.make('Bayonet lug', [(s*x,s*y) for x,y in lug], -1.46, -.22, m.steel, .11)
    return size


def _mpo(m, g, plug):
    size = (15.6, 10.7)
    p = [(-4.25,-2.24),(4.25,-2.24),(4.25,2.24),(1.43,2.24),
         (1.43,2.84),(-1.43,2.84),(-1.43,2.24),(-4.25,2.24)]
    if plug:
        # 24-fibre MT ferrule: two rows of 12, registered on two dowels.
        mt = g.rect(6.42,2.58,.21)
        m.ring('Polarity key', p, mt, 0, 6.84, m.black, .047)
        holes = [m.disk(x,0,.374,24) for x in (-2.3,2.3)]
        fibres = [m.disk((i-5.5)*.25, s*.19, .075, 12) for i in range(12) for s in (-1,1)]
        m.prism_with_holes('MT ferrule', mt, holes+fibres, 0, 6.84, m.grey, .012)
        for f in fibres:
            m.make('Glass fibre', f, 0, 6.84, m.white, .007)
        m.ring('Sliding sleeve', g.rect(12.48,7.51,2.87), g.rect(9.98,6.27,1.36),
               2.52, 6.84, m.cyan, .088)
        m.box('Overmould', 12.6, 7.7, 6.84, 24.2, m.cyan, r=2.93, b=.32)
        for j in range(6):
            m.box('Ribbon flex', 7.6-.73*j, 5.15-.36*j, 24.2+1.6*j, 25.8+1.6*j,
                  m.black, r=1.52, b=.19)
        m.make('Boot end', m.disk(0,0,1.62), 33.8, 34, m.black, .05)
    else:
        _face(m, g, size, g.rect(12.74,7.77,3), 7.6, m.cyan, 1.65)
        m.ring('MPO latch guide', g.rect(9.61,6.1,1.26), g.port(p,.075), -7.6, 0, m.black, .023)
        for x in (-2.3,2.3):
            m.make('MT guide pin', m.disk(x,0,.337,24), -7.6, -.49, m.steel, .123)
    return size


def _firewire(m, g, plug):
    # IEEE 1394b / nine positions. Unlike Micro-B the central tongue travels
    # with the cable, and has a key slot between the two pairs on its underside.
    size = (14.2, 9.85)
    p = [(-5.13,2.36),(-5.13,-3),(5.13,-3),(5.13,2.36)]
    if plug:
        q = [(x*.945,y*.9) for x,y in p]
        _shield(m, g, p, q, 7.65, m.steel, [])
        for s in (-1,1):
            x = s*3.76
            for d in (-1,1):
                m.box('Hook rail', .29, .63, .06, 7.65, m.steel, x+d*1.1, 2.675, b=.041)
            for z, t in ((.06,.96),(3.62,7.65)):
                m.box('Folded clasp', 1.91, .27, z, t, m.steel, x, 2.855, b=.048)
            _spring(m, 'Hook', x, 1.09,
                    [(2.36,1.15),(2.61,1.15),(3.05,2.5),(2.52,3.85),(2.36,3.85)], m.steel)
        tongue = [(-4.31,-1.34),(-.64,-1.34),(-.64,-.29),(.64,-.29),(.64,-1.34),
                  (4.31,-1.34),(4.31,1.22),(-4.31,1.22)]
        m.make('Keyed dielectric', tongue, .42, 7.65, m.black, .062)
        _hood(m, 'FireWire', 7.65, m.black, relief=6.6)
    else:
        hole = [(-5.24,-3.11),(5.24,-3.11),(5.24,3.16),(2.39,3.16),
                (2.39,2.47),(-2.39,2.47),(-2.39,3.16),(-5.24,3.16)]
        _face(m, g, size, g.port(hole,.42), 7.82, m.black)
        m.ring('FireWire screen', g.port(hole,.42), hole, -7.82, 0, m.steel, .027)
        m.box('Top insert', 8.8, .63, -7.82, -.72, m.black, y=1.685, b=.062)
        m.box('Bottom insert', 8.8, 1.08, -7.82, -.72, m.black, y=-2.03, b=.062)
        m.box('Centre post', .97, 1.03, -7.82, -.72, m.black, y=-.975, b=.078)
    for s, n, y in ((1,5,1.22),(-1,4,-1.34)):
        for i in range(n):
            x = (i-(n-1)/2)*1.28
            if s == -1:
                x += -.44 if i < 2 else .44
            z, t = (.77,7.65) if plug else (-7.82,-.96)
            m.box('IEEE 1394 contact', .42, .066, z, t, m.brass,
                  x, y+s*(.033 if plug else .117), b=.014)
    return size


def _scart(m, g, plug):
    # 20 stamped contacts in staggered rows. The keyed screen is contact 21.
    size = (47.1, 15.5)
    p = [(-20.7,-4.58),(-20,-5.28),(20,-5.28),(20.7,-4.58),
         (20.7,-3.31),(19.21,-3.31),(19.21,-.65),(20.7,-.65),
         (20.7,4.58),(20,5.28),(-20,5.28),(-20.7,4.58)]
    pins = [((i-4.5+s*.25)*3.81,2.13*s) for s in (-1,1) for i in range(10)]
    if plug:
        q = [(x*.98,y*.92) for x,y in p]
        q[4:8] = [(20.286,-3.71),(18.81,-3.71),(18.81,-.25),(20.286,-.25)]
        m.ring('SCART ground', p, q, 0, 8.25, m.brass, .055)
        insert = [(2*x-u,2*y-v) for (x,y),(u,v) in zip(q,g.port(q,.038))]
        m.make('SCART insulator', insert, 7.36, 8.25, m.black, .056)
        for x,y in pins:
            m.box('Euroconnector blade', .36, 1.93, .49, 7.36, m.brass, x, y, b=.091)
        _hood(m, 'SCART', 8.25, m.black, relief=9.8)
    else:
        _face(m, g, size, g.port(p,.135), 8.66, m.black, 1.15)
        holes = [g.transform(g.rect(.88,2.41,.12),x,y) for x,y in pins]
        insert = [(x*.96,y*.835) for x,y in p]
        insert[3:8] = [(19.872,-4.16),(19.872,-3.96),(18.48,-3.96),(18.48,.11),(19.872,.11)]
        m.prism_with_holes('SCART carrier', insert, holes, -8.66, -.42, m.grey, .045)
    return size


def _card(m, g, kind, plug):
    # SD Association form factors. Use edge grips only; the gold pads remain
    # uncovered. Centre on the slot, even where one edge of the card is relieved.
    micro = kind == 'MicroSD'
    w,h,length = (11,1,15) if micro else (24,2.1,32)
    size = (w+3.6,h+3.1)
    if micro:
        edge = [(-4.2,0),(5.5,0),(5.5,14.5),(5,15),(-5,15),(-5.5,14.5),
                (-5.5,9.6),(-4.83,8.95),(-4.83,7.65),(-5.5,7.65),(-5.5,6.04),(-4.2,4.74)]
        # Two first-mate power fingers extend farther towards the nose.
        pads = [(.65+1.1*(i-3.5), .81, .67 if i in (3,5) else .98, 3.94) for i in range(8)]
    else:
        edge = [(-8.85,0),(12,0),(12,31.31),(11.31,32),(-11.31,32),(-12,31.31),
                (-12,12.42),(-10.54,12.42),(-10.54,6.08),(-12,6.08),(-12,3.15)]
        pads = [(x,1.48 if i not in (0,8) else 1.1,1.29 if i in (3,6) else 1.9,6.74)
                for i,x in enumerate((-8.86,-6.8,-4.3,-1.8,.7,3.2,5.7,8.2,10.34))]
    if plug:
        _to_xz(m.make('Hood', edge, -h/2+.044, h/2-.044, m.black, .074))
        for x, width, z, t in pads:
            m.box('Flash card contact', width, .044, z, t, m.brass, x, -h/2+.022, b=.012)
        if not micro:
            m.box('Write protect tab', 1.44, 1.76, 6.53, 9.71, m.white, -11.26, b=.13)
        label_w = w*(.71 if micro else .81)
        _broad_face(m, g, 'Memory label', label_w, 2.05, length-1.2, h/2-.044, h/2-.018,
                    m.black if micro else m.blue, r=.43)
        _broad_face(m, g, 'Label band', label_w-.3, 2.32, length*.46, h/2-.018, h/2, m.red, r=.22)
        for j, f in enumerate((.72,.55,.36)):
            z = length*(.57+j*.084)
            m.box('Print', label_w*f, .018, z, z+.27, m.white,
                  label_w*(f-.77)/2, h/2-.009, b=.005)
    else:
        _face(m, g, size, g.rect(w+1.25,h+1,.35), length*.78, m.black)
        m.ring('Card guide', g.rect(w+1.25,h+1,.35), g.rect(w+.19,h+.16,.092),
               -length*.78, 0, m.steel, .026)
        for x, width, _, _ in pads:
            m.box('Wiper', width*.52, .062, -length*.78, -length*.34,
                  m.brass, x, -h/2-.049, b=.016)
    return size


def _fc(m, g, plug):
    # FC/PC. A fixed index tab clocks the fibre, independently of the nut.
    size = (16, 16)
    if plug:
        _ceramic(m, 0, 1.25, 11.14)
        m.ring('FC keyed nose', _keyed_circle(2.48,.595,3.15), m.disk(0,0,1.96),
               3.57, 11.14, m.steel, .049)
        m.ring('Locknut lip', m.disk(0,0,5.14), m.disk(0,0,4.14),
               6.28, 11.14, m.steel, .077)
        _round_grip(m, 'FC-Fiber', 11.14, m.steel, m.blue, 13.6, True)
    else:
        holes = [m.disk(0,0,5.56)]
        holes.extend(m.disk(s*5.92,t*5.92,.89,24) for s in (-1,1) for t in (-1,1))
        m.prism_with_holes('FC bulkhead', g.rect(*size,1.52), holes, -10, 0, m.steel, .076)
        m.box('Jack backing', *size, -10.77, -10, m.black, r=1.52)
        m.ring('FC centring sleeve', m.disk(0,0,1.81), m.disk(0,0,1.32), -10, 0, m.ivory, .02)
        # One recess cut into the bore at +Y for the index tab.
        bore = _keyed_circle(2.61,.742,3.32)
        holder = m.ring('FC keyway', m.disk(0,0,3.64), bore, -10, -.054, m.steel, .028)
        m.cue(holder, 'FC keyway', [(s*x,y,-.054) for s in (-1,1)
                                   for x,y in ((.9,2.67),(.9,3.2),(.38,3.48))])
        for j in range(10):
            z = -7.42+j*.72
            m.ring('Thread crest', m.disk(0,0,3.97), m.disk(0,0,3.64), z, z+.43, m.steel, .084)
    return size


def _e2000(m, g, plug):
    size = (13.6, 13.6)
    blue = g.mat('Optical blue', (.016,.232,.63), 0, .32)
    if plug:
        _ceramic(m, 0, 1.25, 10.84)
        m.ring('E2000 nose', g.rect(6.36,5.7,2.62), m.disk(0,0,1.96),
               3.35, 10.84, blue, .094)
        # Open spring-loaded dust shutter, resting along the top of the plug.
        _spring(m, 'Shutter hinge', 0, 5.22, m.disk(3.4,3.99,.55,20), m.black)
        for s in (-1,1):
            seat = [(2.61,1.825),(2.735,1.662),(2.735,3.655),(2.61,3.655)]
            m.make('Hinge seat', [(s*x,y) for x,y in seat[::s]], 3.63, 4.37, blue, .038)
        _broad_face(m, g, 'Dust shutter', 4.89, 4.54, 9.68, 3.34, 3.87, m.black,
                    [m.disk(0,7.09,1.41)], .52)
        liner = m.make('Shutter liner', m.disk(0,7.09,1.41), -3.87, -3.53, m.grey, .046)
        _to_xz(liner)
        m.cue(liner, 'Dust shutter', [(x,3.87,z) for x in (-.8,.8) for z in (6.29,7.09,7.89)])
        m.box('Overmould', 8.5, 8.7, 10.84, 24.12, blue, r=1.42, b=.39)
        m.make('Boot flange', m.disk(0,0,4.23), 24.12, 25.3, blue, .17)
        for j in range(8):
            z = 25.3+j*12.7/8
            m.make('Tapered gaiter', m.disk(0,0,3.7-.279*j), z, z+12.7/8, m.green, .134)
    else:
        p = [(-3.31,-2.98),(3.31,-2.98),(3.31,2.98),(2.78,2.98),
             (2.78,4.21),(-2.78,4.21),(-2.78,2.98),(-3.31,2.98)]
        _keyed_adapter(m, g, size, p, 10, blue, 1.1)
        m.ring('E2000 alignment sleeve', m.disk(0,0,1.82), m.disk(0,0,1.316), -10, 0, m.ivory, .023)
    return size


def build(kind, plug):
    import generate as g
    import models as m

    if kind == 'DVI':
        return _dvi(m, g, plug)
    if kind == 'Lightning':
        return _lightning(m, g, plug)
    if kind == 'RJ11':
        return _rj11(m, g, plug)
    if kind == 'TOSLINK':
        return _toslink(m, g, plug)
    if kind in ('Mini-DIN','S-Video'):
        return _mini_din(m, g, kind, plug)
    if kind == 'LC-Duplex':
        return _lc(m, g, plug)
    if kind == 'SC-Fiber':
        return _sc(m, g, plug)
    if kind == 'ST-Fiber':
        return _st(m, g, plug)
    if kind == 'MPO':
        return _mpo(m, g, plug)
    if kind == 'FireWire':
        return _firewire(m, g, plug)
    if kind == 'SCART':
        return _scart(m, g, plug)
    if kind in ('SD','MicroSD'):
        return _card(m, g, kind, plug)
    if kind == 'FC-Fiber':
        return _fc(m, g, plug)
    if kind == 'E2000':
        return _e2000(m, g, plug)
    return _data(m, g, kind, plug)

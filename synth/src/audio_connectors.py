"""BNC coaxial connector with two opposed bayonet entries (mm, +Z mating axis)."""
from math import acos, cos, pi, sin

from connector_spec import Spec
from industrial_connectors import _boot, _fluted, _loft


SPECS = {
    'BNC': Spec('BNC', 7.35, 9.2, 38, 'din_panel rack', symmetry=2),
}


def _circle(r):
    return [(r*cos(i*pi/32), r*sin(i*pi/32)) for i in range(64)]


def _double_d(radius, flat):
    """Bulkhead profile with two opposed flats normal to the lug axis."""
    a = acos(flat/radius)
    arc = [a + i*(pi-2*a)/22 for i in range(23)]
    return [(s*radius*cos(t), s*radius*sin(t)) for s in (1,-1) for t in arc]


def _sector(ri, ro, a, b):
    """A split spring contact, or an open slot in a coupling sleeve."""
    n = max(4, round((b-a)*13))
    arc = [(cos(a+(b-a)*j/n), sin(a+(b-a)*j/n)) for j in range(n+1)]
    return [(ro*x, ro*y) for x, y in arc] + [(ri*x, ri*y) for x, y in reversed(arc)]


def _bayonet(m, inner, outer, depth):
    # Two opposing J-shaped entry slots. At full approach the lugs are in the
    # transverse channel. The actual twisting operation is outside this dataset.
    for a in (0, pi):
        lip = m.make('Bayonet entry', _sector(inner,outer,a+.226,a+pi-.226), 0, 2.66, m.steel, .059)
        # Inside the open part of the J, the lower lip is exposed at z=2.66.
        m.cue(lip, 'bayonet slot', [(r*cos(a+t),r*sin(a+t),2.66)
                                   for t in (.52,.86,1.2) for r in (outer-.95,outer-.18)])
        m.make('Bayonet lock', _sector(inner,outer,a+1.38,a+pi-.226), 2.66, 5.16, m.steel, .05)
    m.ring('Retainer', _circle(outer), _circle(inner), 5.16, depth, m.steel, .04)


def build(kind, plug):
    import generate as g
    import models as m
    s = SPECS[kind]
    r, outer, pin, deep, w = 4.83, 6.55, .665, 6.2, 19
    inner = r+.067
    face = deep*.43
    if plug:
        _bayonet(m, inner, outer, deep)
        _loft('Plated core', [(.13*deep, _circle(.62*pin)), (.13*deep+pin*.68, _circle(pin)),
                              (face, _circle(pin))], m.brass)
        m.make('PTFE insert', _circle(r*.54), face, deep, m.coolwhite, .046)
        m.ring('Concentric shield', _circle(r*.626), _circle(r*.54),
               face-.43, deep, m.steel, .034)
        z, back = s.grasp_z-.86, s.end*.72
        m.make('Crimp', _circle(outer), deep, z-.49, m.steel, .25)
        m.make('Dielectric spacer', _circle(.93*s.grip), z-.49, z, m.black, .04)
        m.make('Ferrule', _fluted(s.grip, 56, .18), z, back, m.steel, .056)
        _boot(.89*s.grip, back, s.end, m.green)
    else:
        depth = deep+3
        outline = g.rect(w, w, w*.17)
        # The panel cutout keys the barrel against locking torque. The
        # opposing flats still identify the lug axis under a seated sleeve.
        radius, flat = w*.48, 7.9
        m.ring('Jack block', outline, _double_d(radius+.06,flat+.06), -depth, -.84, m.grey, .09)
        m.make('Black end stop', outline, -depth-.75, -depth, m.black, .14)
        housing = _circle(outer+.125)
        boss = m.ring('Double-D barrel', _double_d(radius,flat), housing, -depth, 0, m.steel, .04)
        for side, sign in (('left',-1), ('right',1)):
            m.cue(boss, side+' barrel flat', [(sign*(flat-d),y,0)
                                             for d in (.14,.86) for y in (-3.96,0,3.96)])
        bore = r*.675
        m.ring('Bayonet socket', _circle(r), _circle(bore), -deep, 0, m.steel, .026)
        for a, sign in ((0,1), (pi,-1)):
            lug = m.make('Locking lug', _sector(r, outer-.24, a-.153, a+.153),
                         -3.09, -1.47, m.steel, .13)
            m.cue(lug, 'locking lug', [(sign*x,y,-1.47) for x in (5.08,6.04) for y in (-.52,0,.52)])
        crown = -deep+face-.61
        # The female contact is a split tube, not a painted centre dot.
        m.ring('Receptacle PTFE', _circle(bore), _circle(pin+.18),
               -deep, crown, m.coolwhite, .036)
        for i in range(4):
            a = i*pi/2
            m.make('Contact jaw', _sector(pin+.046,pin+.18,a+.064,a+1.507),
                   -depth, crown, m.brass, .017)
        m.ring('Housing floor', housing, _circle(pin+.18),
               -depth, -deep, m.black, .053)
    return w, w

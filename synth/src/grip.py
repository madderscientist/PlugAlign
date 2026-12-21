"""Physical gripping surfaces shared by wrist generation and grip QA (mm)."""
import models as m
import recipes
import pin_key
from connector_catalog import SPECS


def _section(mesh, z):
    """XY section at the centre of one tread, before the small edge bevels."""
    points = []
    for edge in mesh.edges:
        a, b = (mesh.vertices[i].co for i in edge.vertices)
        if (a.z <= z) != (b.z <= z):
            p = a.lerp(b, (z-a.z)/(b.z-a.z))
            points.append((p.x, p.y))
    return points


def _crown(points, side, left, right):
    """Outer chain on one side. Bridge narrow knurl valleys, not the whole arc."""
    heights = {}
    for x, y in points:
        heights[x] = max(heights.get(x, -float('inf')), side*y)
    chain = []
    for x, y in sorted(heights.items()):
        while len(chain) >= 2:
            (a, b), (c, d) = chain[-2:]
            if (c-a)*(y-d) < (d-b)*(x-c) - 1e-6:
                break
            chain.pop()
        chain.append((x, y))

    def at(x):
        for (a, b), (c, d) in zip(chain, chain[1:]):
            if a <= x <= c:
                return x, b+(x-a)*(d-b)/(c-a)
        raise ValueError('Rib outside grasp land')

    return [at(left)] + [p for p in chain if left+.03 < p[0] < right-.03] + [at(right)]


def _tread(points, z, mat):
    # The two Powerpole housings, for example, have separate coloured treads.
    lo = min(x for x, y in points)
    hi = max(x for x, y in points)
    cx, half = (lo+hi)/2, (hi-lo)*.23
    for side in (-1, 1):
        path = _crown(points, side, cx-half, cx+half)
        if max(y for x,y in path) - min(y for x,y in path) < 1e-5:
            m.box('Overgrip', 2*half, .91, z, z+.8, mat, cx,
                  side*(path[0][1]+.08), .38, .14)
        else:
            # Embed 0.375 mm; both broad faces still rise by exactly 0.535 mm.
            inner = [(x, side*(y-.375)) for x, y in path]
            outer = [(x, side*(y+.535)) for x, y in reversed(path)]
            m.make('Overgrip', (inner+outer)[::side], z, z+.8, mat, .14)


def add_ribs(kind, objects, half_width, z):
    """Place three ribs on each broad face without widening the X grasp."""
    names = {'Overmould', 'Hood', 'Moulded cap', 'Ferrule', 'Transceiver shell', 'Boot'}
    if kind not in SPECS and kind not in ('DIN5','XLR','CEE','Schuko'):
        # Keep historical scenes and their factory grip bands unchanged.
        hood = max((o for o in objects if o.name.split('.')[0] in names),
                   key=lambda o: max(v.co.x for v in o.data.vertices))
        front = max(v.co.y for v in hood.data.vertices)
        for side in (-1, 1):
            for j in range(3):
                m.box('Overgrip', half_width*.92, .91, z+.2+j*1.45, z+1+j*1.45,
                      m.grey, 0, side*(front+.08), .38, .14)
        return
    # A round grip may change from a ferrule to a narrower barrel or a
    # fluted section between treads. Take the local outline each time.
    names.update(('Barrel', 'Fluted grip', 'Grip shoulder'))
    lands = [o for o in objects if o.type == 'MESH' and o.name.split('.')[0] in names]
    for j in range(3):
        start = z+.2+j*1.45
        sections = [(o, _section(o.data, start+.4)) for o in lands]
        if not any(p for o, p in sections):
            raise ValueError(f'No rib support at z={start+.4:g}: {kind}')
        for ob, points in sections:
            if points:
                _tread(points, start, ob.data.materials[0])


def build_body(kind, style, z):
    """Build the same styled plug for the wrist sampler and grip audit."""
    import generate as g
    _, builder, half, _ = m.sources[kind]
    if kind == 'PinKey':
        return builder(kind, True, style)
    size = builder(kind, True)
    if style == 'ribbed':
        objects = [ob for ob in g.group.objects if ob.type in ('MESH', 'CURVE')]
        add_ribs(kind, objects, half, z)
    return size


def opening(kind, style, axis, half_width, objects):
    """Nominal pad spacing before fingers.seat fits the individual pads."""
    if axis == 'x':
        if kind == 'PinKey':
            return pin_key.BOW_THICKNESS[style]
        return 2*half_width
    # Exclude forward latches, contacts, indicators and cable relief.
    surfaces = {'Overmould', 'Hood', 'Grip', 'Moulded cap', 'Overgrip', 'Boot'}
    gap = 2*max(abs(v.co.y) for o in objects if o.name.split('.')[0] in surfaces
                for v in o.data.vertices)
    if abs(gap - recipes.thickness(kind, style)) > .001:
        raise ValueError(f'Grasp envelope differs from recipe: {kind}/{style} {gap:g}')
    return gap

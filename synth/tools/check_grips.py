"""Audit every distinct grip with the production finger meshes.

blender -b --python-exit-code 1 -P synth/tools/check_grips.py -- --out /tmp/grips.json
Pass --plug XT60 ATX24 to restrict the audit. Socket styles and carriers do
not affect the plug or jaw geometry, so a grip is built once per combination.
"""
import argparse
import json
import random
import sys
from math import pi
from pathlib import Path

import bpy
from mathutils import Matrix, Vector
from mathutils.bvhtree import BVHTree

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / 'src'))
import carriers
import fingers
import generate as g
import grip
import models as m
import recipes


def make_body(kind, style):
    """Use the same grip bands and measurement surfaces as devices.prepare."""
    _, _, half, z = m.sources[kind]
    g.R = random.Random(489)
    g.setup(kind)
    m.init()
    width = max(grip.build_body(kind, style, z))
    bpy.context.view_layer.update()
    body = {o for o in g.group.objects if o.type == 'MESH'}
    if style == 'ribbed':
        check_ribs(kind, body)
    carriers.plug_lead(kind, m.end[kind], z, width, half)
    bpy.context.view_layer.update()
    # Curved leads (including LC breakouts) and the flat SATA ribbon are
    # additional obstacles, never valid grasp surfaces.
    leads = []
    for ob in set(g.group.objects)-body:
        if ob.type not in ('MESH','CURVE'):
            continue
        evaluated = ob.evaluated_get(g.graph)
        mesh = evaluated.to_mesh()
        leads.append(BVHTree.FromPolygons([v.co.copy() for v in mesh.vertices],
                                          [tuple(p.vertices) for p in mesh.polygons]))
        evaluated.to_mesh_clear()
    if bool(leads)!=(m.end[kind] is not None):
        raise ValueError(f'Unexpected cable count: {kind}')
    return body, width, leads


def check_ribs(kind, body):
    """Probe the evaluated tread at its centre and towards both ends.

    A single middle intersection is not enough: a flat bar can be floating
    at both ends on a circular grip.
    """
    ribs = {o for o in body if o.name.split('.')[0] == 'Overgrip'}
    if len(ribs) < 6:
        raise ValueError(f'Incomplete rib set: {kind}')
    z0 = m.sources[kind][3]
    shell = [BVHTree.FromObject(o, g.graph) for o in body-ribs
             if max(p[2] for p in o.bound_box) > z0 and min(p[2] for p in o.bound_box) < z0+4]
    for rib in ribs:
        tree = BVHTree.FromObject(rib, g.graph)
        xs, ys, zs = zip(*rib.bound_box)
        # Key ribs run along Y on the two X faces of the bow.
        across = kind == 'PinKey'
        if across:
            xs, ys = ys, xs
        side = 1 if sum(ys) > 0 else -1
        z = (min(zs)+max(zs))/2
        for fraction in (.05, .15, .25, .375, .5, .625, .75, .85, .95):
            x = min(xs) + fraction*(max(xs)-min(xs))
            coord = 0 if across else 1
            direction = Vector((side,0,0) if across else (0,side,0))
            origin = Vector((0,x,z) if across else (x,0,z))
            outside = origin + 100*direction
            inner = tree.ray_cast(origin, direction)[0]
            outer = tree.ray_cast(outside, -direction)[0]
            hits = [b.ray_cast(outside, -direction)[0] for b in shell]
            skin = max((side*p[coord] for p in hits if p is not None), default=0)
            if inner is None or outer is None or not side*inner[coord]+.02 < skin < side*outer[coord]-.02:
                raise ValueError(f'{kind}: unsupported or buried {rib.name} at x={x:g}, z={z:g}')


def probe_trees(body, axis, z):
    """Bracket contact independently of the adjustment made by fingers.seat.

    At +0.01 mm per pad there must be no penetration, at -0.04 mm both
    pads must touch. The latter includes the tolerated pad asymmetry.
    """
    unit = Vector((1,0,0) if axis == 'x' else (0,1,0))
    vertices, faces = [], []
    for ob in body:
        if max(p[2] for p in ob.bound_box) < z-.05:
            continue
        mesh = ob.evaluated_get(g.graph).data
        start = len(vertices)
        vertices.extend(v.co.copy() for v in mesh.vertices)
        faces.extend(tuple(start+i for i in p.vertices) for p in mesh.polygons)

    def shifted(delta):
        offset = unit * delta
        return BVHTree.FromPolygons([v+offset for v in vertices], faces)

    return {s: (shifted(-.01*s), shifted(.04*s)) for s in (-1,1)}


def check_grip(row, body, width, probes, leads):
    jaw, axis = row['gripper'], row['grasp_axis']
    gap = row['nominal_mm']
    z = m.sources[row['plug']][3]
    existing = set(g.group.objects)
    fingers.build(jaw, gap/2, z, width)
    jaws = set(g.group.objects) - existing
    for ob in jaws:
        ob['finger_side'] = 1 if ob.data.vertices[0].co.x > 0 else -1
        if axis == 'y':
            ob.data.transform(Matrix.Rotation(pi/2, 4, 'Z'))
    coord = 0 if axis == 'x' else 1
    nominal = {ob: ob.data.vertices[0].co[coord] for ob in jaws}
    fitted = fingers.seat(jaws, body, axis, gap, z)
    row.update(seated_mm=round(fitted, 5), correction_mm=round(fitted-gap, 5))
    bpy.context.view_layer.update()
    sides = {}
    shifts = []
    for side, (opened, closed) in probes.items():
        parts = [ob for ob in jaws if ob['finger_side'] == side]
        moves = [side*(ob.data.vertices[0].co[coord] - nominal[ob]) for ob in parts]
        if not moves or max(moves)-min(moves) > .001:
            raise ValueError(f'Missing or separated finger parts at pad {side}')
        shifts.append(sum(moves)/len(moves))
        pads = [BVHTree.FromObject(ob, g.graph) for ob in parts]
        sides[side] = pads
        if any(tree.overlap(opened) for tree in pads):
            raise ValueError(f'Penetration at pad {side}')
        if not any(tree.overlap(closed) for tree in pads):
            raise ValueError(f'Air gap at pad {side}')
        if any(tree.overlap(lead) for tree in pads for lead in leads):
            raise ValueError(f'Cable intersects pad {side}')
    if any(a.overlap(b) for a in sides[-1] for b in sides[1]):
        raise ValueError('Opposing fingers intersect')
    row['pad_offsets_mm'] = [round(x, 5) for x in shifts]
    row['checked_leads'] = len(leads)
    if abs(gap + sum(shifts) - fitted) > .001:
        raise ValueError('Reported grasp opening differs from fitted meshes')


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--plug', nargs='+', choices=tuple(m.sources))
    parser.add_argument('--out', type=Path)
    args = parser.parse_args(sys.argv[sys.argv.index('--')+1:] if '--' in sys.argv else [])
    selected = set(args.plug or m.sources)
    groups = {}
    for r in recipes.recipes():
        if r['plug'] in selected:
            key = (r['plug'], r['plug_style'], r['grasp_axis'])
            groups.setdefault(key, set()).add(r['gripper'])
    rows = []
    current = None
    for (kind, style, axis), grippers in groups.items():
        if current != (kind, style):
            body, width, leads = make_body(kind, style)
            current = kind, style
        gap = grip.opening(kind, style, axis, m.sources[kind][2], body)
        probes = probe_trees(body, axis, m.sources[kind][3])
        for jaw in sorted(grippers):
            row = dict(plug=kind, plug_style=style, grasp_axis=axis,
                       gripper=jaw, nominal_mm=round(gap, 5))
            try:
                check_grip(row, body, width, probes, leads)
            except ValueError as exc:
                row['error'] = str(exc)
                print('GRIP ERROR', kind, style, axis, jaw, exc, flush=True)
            rows.append(row)
    if args.out:
        args.out.parent.mkdir(parents=True, exist_ok=True)
        args.out.write_text(json.dumps(rows, indent=2)+'\n')
    failures = sum('error' in r for r in rows)
    missing = selected - {r['plug'] for r in rows}
    print(f'{len(selected)} plugs, {len(rows)} distinct grips, {failures} errors', flush=True)
    if failures or missing:
        raise RuntimeError(f'{failures} failed grips; no compatible grips for {sorted(missing)}')


if __name__ == '__main__':
    main()

"""Check connector meshes and an aligned axial fit without rendering.

blender -b -t 5 --python-exit-code 1 -P synth/tools/check_connector_meshes.py -- --out /tmp/meshes.json
Use --plug GB2099_CN XT60 to select families. Depths are model dimensions,
not hardware tolerances. No thread motion, twist locking or finger geometry.
"""
import argparse
import json
from math import isfinite
from pathlib import Path
import random
import sys

import bmesh
import bpy
from mathutils import Matrix, Vector
from mathutils.bvhtree import BVHTree

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / 'src'))
import generate as g
import models as m
import carriers
import recipes
import pin_key


# Nominal travel to the first stop (shoulder, insert, or socket floor), mm.
# Measure a little short of the stop to exclude intended face-to-face contact.
SEAT = {
    'PinKey':pin_key.TRAVEL,
    # Original 17 fixtures use shallow visual backstops.
    'USB-A':4, 'USB-C':4, 'HDMI':5, 'DP':5, 'DE9':1.28, 'VGA':1.28,
    'RJ45':7.94, 'SFP':49, 'QSFP28':52.4, 'NEMA1':5, 'NEMA5':5, 'BS1363':5,
    'Schuko':5, 'AS3112':5, 'T12':5, 'XLR':4, 'DIN5':4, 'CEE':4,
    'GB2099_CN': 15.55,  # raised roots of the two blades
    'IEC_C13': 15, 'IEC_C7': 10.5, 'IEC_C5': 11.5, 'IEC_C19': 17,
    'XT60': 7.7, 'Anderson': 8, 'Deans_T': 7.7, 'Phoenix_TB': 7.45, 'SATA': 6.5,
    'SATA-Power': 6.5, 'Molex4': 9.3, 'ATX24': 7.85, 'PCIe8': 7.85,
    '12VHPWR': 6.1, 'JST-XH': 5.1,
    'USB-B': 9, 'Micro-USB': 5.3, 'Mini-USB': 5.8, 'USB3-MicroB': 5.3,
    'DVI': 5.95, 'Mini-DP': 7, 'Mini-HDMI': 7.2, 'Lightning': 6.8,
    'RJ11': 11, 'TOSLINK': 6.45, 'Mini-DIN': 6.94, 'S-Video': 6.94,
    'LC-Duplex': 10.6, 'SC-Fiber': 9.6, 'ST-Fiber': 9.22, 'MPO': 6.84,
    'FireWire': 7.65, 'SCART': 7.78, 'SD': 24.96, 'MicroSD': 11.7,
    'FC-Fiber': 10, 'E2000': 10, 'USB3-B': 9.4, 'Micro-HDMI': 5.64,
    'M12': 7.4, 'M8': 5.4, 'GX16': 8.37, 'MIL5015': 12.5, 'SpeakON': 16.8,
    'Europlug': 19, 'Type-L': 19, 'Type-N': 19, 'Type-E': 19, 'Type-K': 19,
    'Type-H': 17.8, 'Type-D': 20.6, 'NEMA-L21': 19.52, 'OBD2': 14,
    # Vehicle dielectric / gasket reaches the charge backstop before the guard.
    'EV-Type2': 30.33, 'EV-J1772': 28.33, 'EV-CCS': 30.33,
    'EV-GBT': 30.38, 'EV-CHAdeMO': 32.82,
    'BNC': 6.2,
}


def inspect(objects, stage, side, row):
    """Check each solid before and after modifiers. Build BVHs only for the fit."""
    points, trees, volumes = [], {}, []
    plug = side == 'plug_meshes'
    for ob in objects:
        obj = ob if stage == 'raw' else ob.evaluated_get(g.graph)
        bm = bmesh.new()
        try:
            bm.from_mesh(obj.data)
            bm.transform(obj.matrix_world)
            bm.normal_update()
            bad_edges = sum(not e.is_manifold for e in bm.edges)
            bad_winding = sum(e.is_manifold and not e.is_contiguous for e in bm.edges)
            bad_faces = sum(not (.99 < f.normal.length_squared < 1.01) for f in bm.faces)
            volume = bm.calc_volume(signed=True)
            volumes.append(volume)
            if bad_edges or bad_winding or bad_faces or not (isfinite(volume) and volume > 0):
                row['errors'].append(f'{side} {stage} {ob.name}: {bad_edges} nonmanifold edges, '
                                     f'{bad_winding} winding errors, {bad_faces} invalid normals, '
                                     f'signed volume {volume:g} mm³')
            verts = [v.co.copy() for v in bm.verts]
            points.extend(verts)
            if stage == 'evaluated' and verts:
                if plug:
                    if min(p.z for p in verts) > row['insertion_mm']:
                        continue
                    bm.transform(Matrix.Translation((0, 0, -row['insertion_mm'])))
                trees[ob.name] = BVHTree.FromBMesh(bm), next(iter(bm.verts)).co.copy()
        finally:
            bm.free()

    lo, hi = min(p.z for p in points), max(p.z for p in points)
    rim = [p for p in points if p.z == 0]
    row[side][stage] = dict(z_mm=[lo, hi], vertices=len(points), rim_vertices=len(rim),
                            min_signed_volume_mm3=min(volumes))
    if (lo if plug else hi) != 0 or len(rim) < 2:
        row['errors'].append(f'{side} {stage}: expected first contact at z=0, got [{lo:g}, {hi:g}]')
    if plug:
        kind = row['plug']
        # Cards and unpatched SFP modules terminate at the housing.
        end = {'SD': 32, 'MicroSD': 15, 'SFP': 62, 'PinKey':pin_key.END}.get(kind, m.end[kind])
        if abs(hi-end) > .0001:
            row['errors'].append(f'plug {stage}: tail at {hi:g}, expected {end:g} mm')
    else:
        w, h = row['socket_size_mm']
        x = y = 0
        if m.sources[row['plug']][1] is m.mains:
            w,h=m.mains_face_size(row['plug'],w,h)
        if row['site']:
            # GB2099_CN reports the size of ONE port; the lid spans all ports.
            w, h, x, y, *_ = m.CN_LIDS[row['site']]
        if any(abs(p.x-x) > w/2+.001 or abs(p.y-y) > h/2+.001 for p in points):
            row['errors'].append(f'socket {stage}: outside {w:g} x {h:g} mm footprint')
    return rim, trees


def inside(point, tree):
    # BVH.overlap only finds crossing surfaces. Also catch a solid completely
    # enclosed by another: an outward-facing first hit means the ray exits it.
    direction = Vector((.413, .517, .751))
    _, normal, _, _ = tree.ray_cast(point, direction)
    return normal is not None and normal.dot(direction) > 0


def support(plug, socket, tips, width):
    """Replicate devices.prepare's offset contact test, after the aligned fit."""
    # The two surfaces coincide at z=0. Exclude tied hits on the plug itself.
    for ob in plug:
        ob.hide_set(True)
    for dx, dy in ((.5, .8), (.075*width, -.05*width), (-.12*width, .1*width)):
        for ob in socket:
            ob.matrix_world = Matrix.Translation((dx, dy, 0))
        bpy.context.view_layer.update()
        for tip in tips:
            hit, loc, n, _, obj, _ = g.sc.ray_cast(
                g.graph, (tip.x, tip.y, -.018), (0, 0, 1), distance=.024)
            if hit and obj in socket and abs(loc.z) < .003 and n.z > .9:
                return dict(offset_mm=[dx, dy], hit_mm=list(loc), normal_z=n.z, object=obj.name)


def check_mount(row, site, style):
    """Check the port against the housing, including fitted seals and cables."""
    kind = row['plug']
    g.R = random.Random(489)
    g.setup(kind)
    m.init()
    size = m.cn_mains(kind,False,site) if kind=='GB2099_CN' else m.sources[kind][1](kind,False)
    socket = {ob for ob in g.group.objects if ob.type=='MESH'}
    z = min(v.co.z for ob in socket for v in ob.data.vertices)
    carriers.build(kind,site,*size,m.grey,style,base_z=z)
    bpy.context.view_layer.update()
    assembly = {ob for ob in g.group.objects if ob.type in ('MESH','CURVE')}
    seal = {ob for ob in assembly if ob.name.startswith(('Seal stripe','Sealing bezel'))}
    bounds, trees = {}, {}
    for ob in assembly:
        ev = ob.evaluated_get(g.graph)
        bounds[ob] = [(min(a),max(a)) for a in zip(*ev.bound_box)]

    def tree(ob):
        if ob not in trees:
            ev = ob.evaluated_get(g.graph)
            mesh = ev.to_mesh()
            trees[ob] = BVHTree.FromPolygons([v.co.copy() for v in mesh.vertices],
                                             [tuple(f.vertices) for f in mesh.polygons])
            ev.to_mesh_clear()
        return trees[ob]

    tag = f'{site}/{style}'
    face = max(bounds[ob][2][1] for ob in assembly-socket)
    if face > .0001:
        row['errors'].append(f'{tag}: carrier extends above the mating plane ({face:g})')
    for ob in assembly-socket:
        for other in (socket if ob in seal else socket|seal):
            # Exclude flush joints: a shared mounting plane is intentional.
            if any(min(b,d)-max(a,c)<.005 for (a,b),(c,d) in zip(bounds[ob],bounds[other])):
                continue
            if tree(ob).overlap(tree(other)):
                row['errors'].append(f'{tag}: {ob.name} intersects {other.name}')
    return dict(carrier=site, style=style, highest_mm=round(face,5))


def check(kind, site, mounts):
    g.R = random.Random(489)
    g.setup(kind)
    m.init()
    size = m.sources[kind][1](kind, True)
    plug = [ob for ob in g.group.objects if ob.type == 'MESH']
    footprint = m.cn_mains(kind, False, site) if site else m.sources[kind][1](kind, False)
    socket = [ob for ob in g.group.objects if ob.type == 'MESH' and ob not in plug]
    bpy.context.view_layer.update()
    row = dict(plug=kind, site=site, socket_size_mm=footprint,
               insertion_mm=round(SEAT[kind]-.1, 4), errors=[])
    if size != footprint or min(size) <= 0:
        row['errors'].append(f'Invalid port dimensions: plug {size}, socket {footprint}')
    if site and tuple(size) != (32, 26):
        row['errors'].append('Expected single GB2099_CN port dimensions 32 x 26 mm')
    results = {}
    for side, parts in (('plug_meshes', plug), ('socket_meshes', socket)):
        row[side] = dict(objects=len(parts))
        inspect(parts, 'raw', side, row)
        results[side] = inspect(parts, 'evaluated', side, row)
    tips, moving = results['plug_meshes']
    _, fixed = results['socket_meshes']
    for p, (a, v) in moving.items():
        for s, (b, u) in fixed.items():
            if a.overlap(b) or inside(v, b) or inside(u, a):
                row['errors'].append(f'Insertion collision: {p} / {s}')
    row['support'] = support(plug, socket, tips, max(size))
    if not row['support']:
        row['errors'].append('No socket support at z=0')
    if mounts:
        sites = [site] if site else recipes.SITES[kind]
        row['mounts'] = [check_mount(row,host,style) for host in sites for style in ('plain','gasket')]
    return row


def main():
    if SEAT.keys() != m.sources.keys():
        raise ValueError(f'Update nominal insertion depths: {sorted(SEAT.keys() ^ m.sources.keys())}')
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--plug', nargs='+', choices=tuple(m.sources))
    parser.add_argument('--out', type=Path)
    parser.add_argument('--mounts',action='store_true',help='Also build each carrier with both finishes')
    args = parser.parse_args(sys.argv[sys.argv.index('--')+1:] if '--' in sys.argv else [])
    selected = list(dict.fromkeys(args.plug or m.sources))
    rows = []
    for kind in selected:
        for site in (('cn_strip', 'wall') if kind == 'GB2099_CN' else (None,)):
            try:
                row = check(kind, site, args.mounts)
            except Exception as exc:
                row = dict(plug=kind, site=site, errors=[f'{type(exc).__name__}: {exc}'])
            for error in row['errors']:
                print('MESH ERROR', kind, site or '', error, flush=True)
            rows.append(row)
    if args.out:
        args.out.parent.mkdir(parents=True, exist_ok=True)
        args.out.write_text(json.dumps(rows, indent=2)+'\n')
    errors = sum(len(r['errors']) for r in rows)
    print(f'{len(selected)} families, {len(rows)} pairs, {errors} errors', flush=True)
    if errors:
        raise RuntimeError('Connector mesh audit failed')


if __name__ == '__main__':
    main()

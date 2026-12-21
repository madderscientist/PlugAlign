"""Wrist-view clocking of circular and shrouded plugs. Importable without Blender."""
import math
from itertools import combinations

import recipes


# Fingers close on local +/-X. Keep the same side of the keyed insert facing
# the wrist, even if the key itself is inside the barrel. Signs refer to the
# plug frame, before the receptacle's independent translation and yaw.
GRASP_SIDE = {
    'M8': -1, 'M12': -1, 'GX16': 1, 'MIL5015': 1,
    'Mini-DIN': 1, 'S-Video': 1, 'ST-Fiber': 1, 'FC-Fiber': 1,
    'Type-E': 1, 'NEMA-L21': 1, 'TOSLINK': 1, 'SpeakON': 1,
    'CEE': -1, 'XLR': -1, 'DIN5': -1,
    'EV-J1772': 1, 'EV-CHAdeMO': 1, 'EV-Type2': 1, 'EV-GBT': 1, 'EV-CCS': 1,
}
# A visible plug feature is mandatory where the geometry permits it. Both
# sides of a BNC have equivalent slots. SpeakON has two different widths.
PLUG_FEATURES = frozenset(('PinKey', 'QSFP28', 'BNC', 'SpeakON', 'TOSLINK', 'CEE', 'XLR', 'DIN5',
                           'EV-J1772', 'EV-CHAdeMO', 'SC-Fiber', 'E2000'))
DIRECTIONAL = PLUG_FEATURES.union(GRASP_SIDE)
MIN_SPAN = 6
MIN_HEIGHT = 2
PLUG_HEIGHT = {'PinKey': 4}  # A grazing view can hide the silhouette of the cuts.
MIN_FINGER = .006
MIN_GAP_ROWS = 4


def project(row, x, y, z=0):
    """Project a point in the plug frame using the recorded wrist camera."""
    camera = row['camera_world_mm']
    delta = [p-axis[3] for p, axis in zip((x, y, z), camera)]
    u, v, depth = [sum(d*axis[i] for d, axis in zip(delta, camera)) for i in range(3)]
    if depth >= 0:
        raise ValueError('Point behind camera')
    w, h = row['resolution']
    focal = w*row['focal_mm']/row['sensor_mm']
    sx, sy = row['shift']
    return w/2-w*sx-focal*u/depth, h/2+w*sy+focal*v/depth


def clear_cn_pair(xy, yaw_deg, others, uv):
    """Both flat blades must favor the same straight pair in mm and pixels."""
    theta=math.radians(yaw_deg)
    c,s=math.cos(theta),math.sin(theta)
    x,y=xy
    # Stay in the central half of the 26 mm row pitch. Keep the middle
    # slot between the blades instead of straddling adjacent five-way groups.
    if abs(s*x-c*y)>6.5 or abs(c*x+s*y)>6 or math.hypot(x,y)>7.5:
        return False
    for blade in (0,-6.35,6.35):
        tip=(blade,0)
        target=(x+c*blade,y+s*blade)
        margin=.55 if blade==0 else .70
        d=math.dist(tip,target)
        px=uv(tip)
        dp=math.dist(px,uv(target))
        for u,v in others:
            rival=(u+c*blade,v+s*blade)
            if d>margin*math.dist(tip,rival):
                return False
            try:
                other=uv(rival)
            except ValueError:
                continue  # Behind the wrist camera.
            if dp>margin*math.dist(px,other):
                return False
    return True


def grip_in_frame(points):
    """Keep the front of both pads in the 640 x 480 crop, even at macro FOV."""
    return all(p and 40 < p[0] < 600 and 45 < p[1] < 435 for p in points)


def probes(objects):
    """Take a stable copy of the local surface samples before moving the scene."""
    from mathutils import Vector
    features = []
    for ob in sorted(objects, key=lambda obj: obj.name):
        for label, coords in ob.get('direction_features', {}).items():
            points = [Vector(coords[i:i+3]) for i in range(0, len(coords), 3)]
            features.append((ob, label, points))
    return features


def visible_feature(features, transform=None, min_height=MIN_HEIGHT):
    """Require a resolved patch on the actual part, not just a visible rim."""
    import generate as g
    camera = g.cam.location
    for ob, label, points in features:
        seen = []
        for p in points:
            world = transform @ p if transform is not None else p
            hit, loc, _, _, first, _ = g.sc.ray_cast(g.graph, camera, (world-camera).normalized())
            if not hit or first != ob or (loc-world).length > .06:
                continue
            u, v = g.uv(loc)
            if 8 < u < g.W-8 and 8 < v < g.H-8:
                seen.append((u, v))
        if len(seen) < max(3, math.ceil(.75*len(points))):
            continue
        # Longest visible baseline and the height above it reject slivers at
        # grazing angles, including a key hidden behind its own lock collar.
        span, a, b = max((math.dist(a, b), a, b) for a, b in combinations(seen, 2))
        if span < MIN_SPAN:
            continue
        dx, dy = b[0]-a[0], b[1]-a[1]
        height = max(abs(dx*(v-a[1]) - dy*(u-a[0])) for u, v in seen)/span
        if height >= min_height:
            return dict(feature=label, visible=len(seen), samples=len(points),
                        span_px=round(span, 3), height_px=round(height, 3))


def verify_direction(row):
    """Check the recorded view against the same requirements outside Blender."""
    kind = row.get('plug')
    if kind not in DIRECTIONAL:
        return
    side = GRASP_SIDE.get(kind)
    axis = row.get('grasp_axis')
    fingers = row.get('finger_fractions', ())
    if (axis not in ('x', 'y') or (axis == 'y' and (side or kind not in recipes.THICKNESS)) or
            row['grasp_angle_deg'] != (90 if axis == 'y' else 0) or
            row['gap_rows'] < MIN_GAP_ROWS or len(fingers) != 2 or min(fingers) < MIN_FINGER):
        raise ValueError(f'Unclear finger reference: {kind}')
    if side and any(row[key][1][3]*side <= 0 for key in ('camera_world_mm', 'camera_in_gripper_mm')):
        raise ValueError(f'Wrong side of indexed grip: {kind}')
    half = row['grasp_opening_mm']/2
    dx, dy = (half, 0) if axis == 'x' else (0, half)
    if half <= 0 or not grip_in_frame(project(row, s*dx, s*dy, row['grasp_height_mm']) for s in (-1, 1)):
        raise ValueError(f'Finger out of frame: {kind}')
    for part in (('plug', 'socket') if kind in PLUG_FEATURES else ('socket',)):
        patch = row.get('direction', {}).get(part)
        height = PLUG_HEIGHT.get(kind, MIN_HEIGHT) if part == 'plug' else MIN_HEIGHT
        if not (patch and patch['feature'] and
                max(3, math.ceil(.75*patch['samples'])) <= patch['visible'] <= patch['samples'] and
                patch['span_px'] >= MIN_SPAN and patch['height_px'] >= height):
            raise ValueError(f'Missing visible {part} feature: {kind}')


def verify_mixed_row(row, index=None):
    """Validate a mounted mixed sample before reuse, packing or export."""
    kind = row.get('plug')
    if (row.get('experiment') != 'mixed' or kind not in recipes.SYMMETRY or
            row.get('family') != kind or row.get('symmetry_order') != recipes.SYMMETRY[kind]):
        raise ValueError(f'Unknown or outdated connector: {kind}')
    if index is not None and row.get('image') != f'images/{index:06}.png':
        raise ValueError(f'Image does not match frame {index}')
    # mount() applies Rx(tilt) @ Rz(-yaw). Its first row is independent of tilt.
    x, y = row['plane_to_world'][0][:2]
    yaw = math.degrees(math.atan2(y, x))
    if not (abs(row['yaw_deg']) <= 45 and abs(yaw-row['yaw_deg']) < .001):
        raise ValueError(f'Yaw disagrees with mount: {kind}')
    if not row.get('contact_verified') or row['gap_rows'] < 2 or min(row['finger_fractions']) <= 0:
        raise ValueError(f'Missing contact or finger gap: {kind}')
    if row['plug_front_fraction'] < (.045 if row['view_mode']=='narrow' else .012):
        raise ValueError(f'Plug occluded: {kind}')
    verify_direction(row)

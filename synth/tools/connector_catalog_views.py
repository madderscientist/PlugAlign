"""Blender: orthographic, true relative scale pairs of the new connector faces.

blender -b -P synth/tools/connector_catalog_views.py -- --out /tmp/pairs --optix
Append --plug M12 XT60 to make just those plates. Not training frames.
"""
import argparse
import random
import sys
from math import pi, radians
from pathlib import Path

import bpy
from mathutils import Matrix, Vector

CODE = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(CODE/'src'))
import carriers
import generate as g
import models as m
from connector_catalog import SPECS


def optix():
    prefs = bpy.context.preferences.addons['cycles'].preferences
    prefs.compute_device_type = 'OPTIX'
    prefs.get_devices()
    for device in prefs.devices:
        device.use = device.type == 'OPTIX'
    names = [d.name for d in prefs.devices if d.use]
    if not names:
        raise RuntimeError('No OptiX device')
    print('CYCLES OPTIX', names, flush=True)


def build_pair(kind, site):
    def assets():
        return [o for o in g.group.objects if o.type in {'MESH', 'CURVE'}]

    m.connector(kind, True)
    plug = assets()
    if kind == 'GB2099_CN':
        w, h = m.cn_mains(kind, False, site)
        carriers.build(kind, site, w, h, m.grey)
        # Retain the rocker, housing and cord; replace the room with the studio.
        for ob in assets():
            if ob.name in {'Workbench', 'Plastered wall'}:
                bpy.data.objects.remove(ob, do_unlink=True)
    else:
        m.connector(kind, False)
    socket = [o for o in assets() if o not in plug]
    bpy.context.view_layer.update()
    return plug, socket


def orient(objects, pitch, side, reverse=False):
    # Turn the plug around Y to show the nose from -Z. Both halves keep +Y
    # up. The left/right reversal is how a mating pair looks face-on.
    rotation = Matrix.Rotation(radians(side), 4, 'Y') @ Matrix.Rotation(radians(pitch), 4, 'X')
    if reverse:
        rotation @= Matrix.Rotation(pi, 4, 'Y')
    points = []
    for ob in objects:
        mat = rotation @ ob.matrix_world
        ob.matrix_world = mat
        # A flexible lead can run out of frame. Fit the actual rigid surfaces.
        if ob.type == 'MESH':
            points.extend(mat @ v.co for v in ob.data.vertices)
    return [Vector([op(column) for column in zip(*points)]) for op in (min, max)]


def arrange(kind, plug, socket):
    # Reveal the contact side on cards, and show the shaft of turned contacts.
    if kind in ('SD', 'MicroSD'):
        pitch, side = -44, 8
    elif kind in ('Lightning', 'RJ11'):
        pitch, side = -28, 9
    elif kind == 'GB2099_CN':
        pitch, side = 34, 26
    elif SPECS[kind].symmetry == 0:
        pitch, side = 16, 38
    else:
        pitch, side = 13, 15
    lo, hi = orient(plug, pitch, side, reverse=True)
    a, b = orient(socket, 7, -9)
    width = max(hi.x-lo.x, b.x-a.x)
    for group, shift in ((plug, -hi.x-.084*width), (socket, -a.x+.084*width)):
        for ob in group:
            ob.location.x += shift
    x0, x1 = lo.x-hi.x-.084*width, b.x-a.x+.084*width
    y0, y1 = min(lo.y, a.y), max(hi.y, b.y)
    scale = 1.105*max(x1-x0, 2*(y1-y0))
    center = Vector(((x0+x1)/2, (y0+y1)/2, 0))
    return scale, center, min(lo.z, a.z)


def studio(scale, center, floor):
    cam, sc = g.cam, g.sc
    cam.data.type = 'ORTHO'
    cam.data.ortho_scale = scale
    cam.location = center + Vector((0, 0, 3*scale))
    cam.rotation_euler = (0, 0, 0)
    sc.render.resolution_x, sc.render.resolution_y = 1280, 640
    sc.view_settings.view_transform = 'AgX'
    tree = sc.world.node_tree
    sky = tree.nodes.new('ShaderNodeTexEnvironment')
    sky.image = bpy.data.images.load(str(CODE/'assets/lighting/studio_small_03_hdri.hdr'), check_existing=True)
    bg = tree.nodes.get('Background')
    tree.links.new(sky.outputs[0], bg.inputs[0])
    bg.inputs[1].default_value = .5
    # A backlit sweep keeps deep bodies from casting silhouettes that could
    # be mistaken for features on the adjacent half of the pair.
    sweep = g.mat('Slate', (.035, .041, .048), 0, .81)
    shader = sweep.node_tree.nodes.get('Principled BSDF')
    shader.inputs['Emission Color'].default_value = (.22, .256, .30, 1)
    shader.inputs['Emission Strength'].default_value = .86
    m.box('Studio', 3*scale, 3*scale, floor-.12*scale, floor-.055*scale, sweep, b=0)
    key, fill = [o for o in g.group.objects if o.type == 'LIGHT']
    for light, direction, strength in ((key, (-.52, .53, .85), 7), (fill, (.65, -.19, .84), 3.6)):
        light.location = center+scale*Vector(direction)
        light.rotation_euler = (center-light.location).to_track_quat('-Z', 'Y').to_euler()
        light.data.energy = strength*scale**2
        light.data.shape = 'RECTANGLE'
        light.data.size, light.data.size_y = .73*scale, .34*scale


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--out', type=Path, required=True)
    parser.add_argument('--plug', nargs='+', choices=tuple(SPECS))
    parser.add_argument('--samples', type=int, default=24)
    parser.add_argument('--optix', action='store_true')
    args = parser.parse_args(sys.argv[sys.argv.index('--')+1:])
    args.out.mkdir(parents=True, exist_ok=True)
    if args.optix:
        optix()
    g.args.samples = args.samples
    for kind in args.plug or SPECS:
        for site in (('cn_strip', 'wall') if kind == 'GB2099_CN' else (None,)):
            name = kind+'_wall' if site == 'wall' else kind
            g.R = random.Random('catalog:'+name)
            g.setup(name)
            m.init()
            studio(*arrange(kind, *build_pair(kind, site)))
            if args.optix:
                g.sc.cycles.device = 'GPU'
                g.sc.cycles.denoising_use_gpu = True
            g.sc.render.filepath = str(args.out.resolve()/(name+'.png'))
            bpy.ops.render.render(write_still=True)


if __name__ == '__main__':
    main()

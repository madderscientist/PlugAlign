"""Mount complete assemblies in the room; keep ground truth in the mating plane frame."""
import bpy,sys,json,math
from mathutils import Matrix,Vector
from pathlib import Path

def mount(row):
    site=row['carrier']
    if site in ('strip','cn_strip','usb_hub','pcb','handheld'):tilt=0
    elif site in ('coupler','extension'):tilt=.95
    else:tilt=math.pi/2
    # Cancel socket roll for fixed equipment; yaw belongs to the grasp.
    R=Matrix.Rotation(tilt,4,'X') @ Matrix.Rotation(-math.radians(row['yaw_deg']),4,'Z')
    row['plane_to_world']=list(map(list,R))
    for o in bpy.context.scene.objects:
        o.matrix_world=R@o.matrix_world
    bpy.context.view_layer.update()
    return R

def overview(row,root,i):
    sc=bpy.context.scene
    cam=sc.camera
    site=row['carrier']
    R=Matrix(row['plane_to_world'])
    size={'pc':150,'switch':152,'optical_switch':156,'rack':173,'wall':149,'strip':225,'extension':139,'coupler':255,
          'cn_strip':122,'usb_hub':104,'pcb':122,'handheld':95,'ev_post':338,
          'dash':150,'din_panel':134,'audio_panel':150,'door_lock':98,'cabinet_lock':86}[site]
    target=R@Vector((*row['xy_mm'],0))
    center=target*.62
    if site in ('extension','coupler'):
        center+=R@Vector((0,0,-.095*size))
        eye=Vector((1.48,-.88,.48))
    elif site in ('strip','cn_strip','usb_hub','pcb','handheld'):eye=Vector((.54,-1.35,1.28))
    else:eye=Vector((.72,-1.62,.37))
    cam.location=center+eye*size
    cam.rotation_euler=(center-cam.location).to_track_quat('-Z','Y').to_euler()
    cam.data.lens=35
    cam.data.shift_x=cam.data.shift_y=0
    sc.cycles.samples=6
    sc.render.filepath=str(root/'context'/f'{i:06}.png')
    bpy.ops.render.render(write_still=True)

if __name__=='__main__':
    root=Path('output/samples').resolve()
    for i in map(int,sys.argv[sys.argv.index('--')+1:]):
        path=root/'metadata'/f'row_{i}.json'
        row=json.loads(path.read_text())
        blend=root/'scenes'/(str(i)+'_'+row['family']+'.blend')
        bpy.ops.wm.open_mainfile(filepath=str(blend))
        sc=bpy.context.scene
        if 'plane_to_world' not in row:
            mount(row)
            sc.render.filepath=str(root/row['image'])
            bpy.context.preferences.filepaths.save_version=0
            bpy.ops.wm.save_as_mainfile(filepath=str(blend))
            path.write_text(json.dumps(row))
            bpy.ops.render.render(write_still=True)
        overview(row,root,i)

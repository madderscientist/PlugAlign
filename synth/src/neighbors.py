"""Seeded occupants in the carrier frame, with conservative swept section bounds."""
import math
import random

import bpy
import numpy as np
from mathutils import Matrix
import carriers
import generate as g
import models as m
import optical


def bake(groups):
    """Batch fixed detail into one mesh per rigid assembly for repeated ray casts."""
    bpy.context.view_layer.update()
    old=[]
    merged=[]
    for name,parts in groups:
        mesh=bpy.data.meshes.new(name)
        slots={}
        verts,faces,indices=[],[],[]
        start=0
        for part in parts:
            ev=part.evaluated_get(g.graph)
            data=ev.data if ev.type=='MESH' else ev.to_mesh()
            material=part.data.materials[0]
            if material not in slots:
                slots[material]=len(slots)
                mesh.materials.append(material)
            xyz=np.empty(len(data.vertices)*3,np.float32)
            data.vertices.foreach_get('co',xyz)
            verts.append(xyz)
            data.calc_loop_triangles()
            tri=np.empty(3*len(data.loop_triangles),np.int32)
            data.loop_triangles.foreach_get('vertices',tri)
            faces.append(tri+start)
            indices.append(np.full(len(tri)//3,slots[material],dtype=np.int32))
            start+=len(data.vertices)
            if ev.type!='MESH':ev.to_mesh_clear()
            old.append(part)
        triangles=np.concatenate(faces)
        mesh.vertices.add(start)
        mesh.vertices.foreach_set('co',np.concatenate(verts))
        mesh.loops.add(len(triangles))
        mesh.loops.foreach_set('vertex_index',triangles)
        mesh.polygons.add(len(triangles)//3)
        mesh.polygons.foreach_set('loop_start',np.arange(0,len(triangles),3,dtype=np.int32))
        mesh.polygons.foreach_set('material_index',np.concatenate(indices))
        mesh.update(calc_edges=True)
        obj=bpy.data.objects.new(name,mesh)
        g.group.objects.link(obj)
        merged.append(obj)
    bpy.data.batch_remove(old)
    g.graph=bpy.context.evaluated_depsgraph_get()
    return merged


def sections(objects, transforms=None):
    """Enclose every triangle over *all* 3 mm slabs it intersects.

    Rigid poses change only XY and yaw. A collision (including containment)
    requires overlapping XY bounds in at least one common slab. Include caps,
    bevels and the full evaluated cable surface, not just spline control points.
    """
    bounds=[]
    for ob in objects:
        ev=ob.evaluated_get(g.graph)
        mesh=ev.to_mesh()
        xyz=np.empty(len(mesh.vertices)*3,np.float32)
        mesh.vertices.foreach_get('co',xyz)
        xyz=xyz.reshape(-1,3)
        if transforms and ob in transforms:
            mat=np.array(transforms[ob])
            xyz=xyz@mat[:3,:3].T+mat[:3,3]
        mesh.calc_loop_triangles()
        indices=np.empty(3*len(mesh.loop_triangles),np.int32)
        mesh.loop_triangles.foreach_get('vertices',indices)
        triangles=xyz[indices.reshape(-1,3)]
        bounds.append((triangles.min(axis=1),triangles.max(axis=1)))
        ev.to_mesh_clear()
    lower,upper=(np.concatenate(v) for v in zip(*bounds))
    lo=np.floor((lower[:,2]-.01)/3).astype(int)
    hi=np.floor((upper[:,2]+.01)/3).astype(int)
    result={}
    for layer in range(max(0,lo.min()),hi.max()+1):
        active=(lo<=layer)&(hi>=layer)
        if active.any():
            a=lower[active,:2].min(axis=0)
            b=upper[active,:2].max(axis=0)
            result[layer]=((a+b)/2,(b-a)/2+.01)
    return result


def conflicts(a,b):
    for layer in a.keys() & b.keys():
        x,u=a[layer]
        y,v=b[layer]
        if np.all(np.abs(x-y)<=u+v):
            return True
    return False


def occupied_plug(port, site, rng):
    """Build from the port origin. Return the lead exits, radius and jacket."""
    color=rng.choice([m.blue,m.black,m.red,m.coolwhite,m.yellow,m.green])
    radius=1.8
    if port in optical.TRAVEL:
        seat=optical.TRAVEL[port]
        width=18.35 if port=='QSFP28' else 13.4
        m.box('Seated transceiver',width,8.5,5,seat,m.steel,r=.41,b=.16)
        tip=optical.tail(port,rng,True)-seat
        return [(s*optical.LC_SPACING/2,-.62,tip) for s in (-1,1)],1.,rng.choice(
            [m.yellow,m.yellow,m.coolwhite,m.blue]),seat
    if port=='RJ45':
        # The transparent housing remains visible between shield and boot.
        start=len(g.group.objects)
        m.network('RJ45',True)
        for ob in list(g.group.objects)[start:]:
            if ob.name.startswith(('Boot','Flex rib')):
                ob.data.materials[0]=color
        seat=7.94 if site=='switch' else 1.9
        return [(0,0,30-seat)],2.65,color,seat
    if site in ('cn_strip','strip'):
        color=rng.choice([m.coolwhite,m.black])
        z=0
        if site=='cn_strip':
            for x in (-6.35,6.35):
                m.box('Seated blade',1.5,6.4,-15.5,0,m.steel,x,r=.16)
        else:
            for x in (-6.35,6.35):
                m.box('Seated blade',1.52,6.25,-4.9,0,m.brass,x,3,b=.16)
        if color==m.coolwhite:
            m.box('USB charger',29,20,z,z+2.1,m.white,r=4.2,b=.57)
            m.box('Charger housing',29,20,z+2.1,z+28,color,r=4.2,b=1)
            m.box('Adapter socket',14,6,z+28,z+28.4,m.black,r=.8)
            m.box('USB cable hood',15,7,z+28.4,z+39,color,r=1.8,b=.62)
            end=z+39
        else:
            m.box('Mains plug',27,19,z,z+16,color,r=6,b=1.4)
            for j in range(3):
                m.box('Grip band',27.6,19.6,z+5+2*j,z+5.94+2*j,color,r=6,b=.28)
            radius=3.1
            end=z+16
    elif port=='XLR':
        m.make('XLR shell',m.disk(0,0,10.1),0,26,m.steel,.5)
        for j in range(3):
            m.make('XLR collar',m.disk(0,0,10.6),26+j*2,28+j*2,m.black,.23)
        end=32
        radius=3.1
        color=m.black
    elif port=='Audio':
        m.make('Jack shoulder',m.disk(0,0,3.78),0,2,m.steel,.17)
        m.make('Audio plug',m.disk(0,0,4.5),2,17,color,.65)
        radius=1.4
        end=17
    elif port=='USB-A' and rng.random()<.46:
        m.box('Thumb drive',15.8,7.6,0,26,color,r=2.1,b=.76)
        m.ring('Keyring eye',g.rect(14,6,2),g.rect(9,3,1),26,30,m.steel,.16)
        m.box('Activity light',4,.25,17,20,m.green,y=3.82,b=.08)
        return [],0,None,0
    else:
        width={'USB-A':15.6,'USB-C':11,'HDMI':18}[port]
        end=18 if port=='HDMI' else 14
        m.box('Connector shoulder',width,7.2,0,1.3,m.grey,r=1.5,b=.31)
        m.box('Cable hood',width,7.2,1.3,end,color,r=1.5,b=.73)
        radius=2.6 if port=='HDMI' else 1.8
    for j in range(4):
        m.make('Moulded flex',m.disk(0,0,radius+1.24-.26*j,20),
               end+1.6*j,end+1.6*(j+1),color,.15)
    return [(0,0,end+6.4)],radius,color,0


def candidate(port, site, xy, rng):
    x,y=xy
    sign=-1 if site=='optical_switch' and y else 1
    start=len(g.group.objects)
    exits,r,color,seat=occupied_plug(port,site,rng)
    transform=Matrix.Translation((x,y,-seat)) @ Matrix.Rotation(math.pi if sign<0 else 0,4,'Z')
    for ob in list(g.group.objects)[start:]:
        ob.data.transform(transform)
    # Fan out before dropping the bundle. Both strands follow the same
    # path so that duplex boots keep their spacing through the bend.
    spread=x*.21+rng.uniform(-1.6,1.6)
    drift=y*.54+rng.uniform(-4,4)
    drop=rng.uniform(78,92)
    reach=42 if y>0 else 0
    if site in ('strip','cn_strip','usb_hub'):
        if site=='cn_strip' and y==0:
            reach=20
        drift+=32*(1 if y>0 else -1)
        spread+=math.copysign(32,x)
    for u,v,z in exits:
        a,b=x+sign*u,y+sign*v
        carriers.cable([(a,b,z),(a,b,z+10),(a+spread*.48,b+drift*.4,z+39+reach*.35),
                        (a+spread,b+drift-13,z+70+reach*.7),(a+spread*1.5,b+drift-drop,z+111+reach),
                        (a+spread*1.7,b+drift-drop-162,z+125+reach)],r,color)
    return ('Occupied '+port,list(g.group.objects)[start:])


class Occupancy:
    """Choose a collision-free subset once and keep it fixed across scene views."""
    def __init__(self,kind,site,width,seed,plug,alternate=None,dense=False):
        ports=carriers.neighbor_ports(kind,site,width)
        self.total=len(ports)
        self.compatible={xy for xy,port in ports.items() if port==kind}
        self.selected=set()
        self.frozen=False
        self.objects={}
        rng=random.Random(f'neighbors:{seed}')
        if not ports or (not dense and rng.random()<.2):
            return
        self.minimum=math.ceil(self.total*(.5 if dense else .2))
        self.count=rng.randint(self.minimum,math.floor(self.total*.8))
        order=list(ports)
        rng.shuffle(order)
        if dense or rng.random()<.45:
            order.sort(key=lambda xy:math.hypot(*xy)>width*1.5)
        parts=[candidate(ports[xy],site,xy,rng) for xy in order]
        self.objects=dict(zip(order,bake(parts)))
        for xy,obj in self.objects.items():
            obj['port_xy_mm']=xy
        bounds={xy:sections([obj]) for xy,obj in self.objects.items()}
        self.blocked={xy:{other for other in order if other!=xy and conflicts(bounds[xy],bounds[other])}
                      for xy in order}
        # Cache the pairs of occupied and moving rectangles sharing a Z slab.
        pairs=[]
        for frame in ([None,alternate] if alternate else [None]):
            moving=sections(plug,frame)
            for i,box in enumerate(bounds.values()):
                for layer in box.keys() & moving.keys():
                    p,h=box[layer]
                    q,k=moving[layer]
                    pairs.append((i,*p,*h,*q,*k))
        data=np.array(pairs)
        self.ids=data[:,0].astype(int)
        self.xy,self.half,self.held,self.pad=np.split(data[:,1:],4,axis=1)

    def fit(self,M):
        if not self.objects:
            return True
        # Separating axes of both oriented boxes. Abs(rotation) maps
        # half-extents to their projections on the opposite pair of axes.
        rot=np.array(M)[:2,:2]
        delta=self.xy@rot.T+np.array(M.translation)[:2]-self.held
        a=np.all(np.abs(delta)<=self.pad+self.half@abs(rot.T),axis=1)
        b=np.all(np.abs(delta@rot)<=self.half+self.pad@abs(rot),axis=1)
        hits=set(self.ids[a & b])
        if self.frozen:
            return not any(i in hits for i,xy in enumerate(self.objects) if xy in self.selected)
        chosen=set()
        for i,xy in enumerate(self.objects):
            if i not in hits and self.blocked[xy].isdisjoint(chosen):
                chosen.add(xy)
                if len(chosen)==self.count:
                    break
        if len(chosen)<self.minimum:
            return False
        if chosen!=self.selected:
            for xy,ob in self.objects.items():
                ob.hide_set(xy not in chosen)
                ob.hide_render=xy not in chosen
            self.selected=chosen
        return True

    def free(self):
        return sorted(self.compatible-self.selected)


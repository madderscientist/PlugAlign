"""Cycles look development for close-range industrial inspection."""
import bpy,json,random
from math import pi,cos,sin
from pathlib import Path

folder=Path(__file__).resolve().parents[1]/'assets/lighting'
_MANIFEST=json.loads((folder/'manifest.json').read_text())
_ENVS=[k for k,v in _MANIFEST.items() if 'hdri' in v]
_SURFACES=[k for k,v in _MANIFEST.items() if 'Diffuse' in v]

def mapping(tree,scale,angle,offset):
    nodes=tree.nodes
    co=nodes.new('ShaderNodeTexCoord')
    m=nodes.new('ShaderNodeMapping')
    tree.links.new(co.outputs['Object'],m.inputs['Vector'])
    m.inputs['Location'].default_value=offset
    m.inputs['Rotation'].default_value[2]=angle
    m.inputs['Scale'].default_value=scale
    return m.outputs[0]

def grain(mat,rng,metal):
    tree=mat.node_tree
    shader=tree.nodes.get('Principled BSDF')
    rough=shader.inputs['Roughness'].default_value
    scale=rng.uniform(.9,4)
    coord=mapping(tree,(scale,scale*(12 if metal else 1),scale),rng.uniform(0,pi),(0,0,0))
    noise=tree.nodes.new('ShaderNodeTexNoise')
    noise.inputs['Scale'].default_value=1.5
    noise.inputs['Detail'].default_value=3
    tree.links.new(coord,noise.inputs[0])
    ramp=tree.nodes.new('ShaderNodeMapRange')
    ramp.inputs[3].default_value=max(.055,rough-.21)
    ramp.inputs[4].default_value=rough+.23
    tree.links.new(noise.outputs[0],ramp.inputs[0])
    tree.links.new(ramp.outputs[0],shader.inputs['Roughness'])
    bump=tree.nodes.new('ShaderNodeBump')
    bump.inputs['Distance'].default_value=.009 if metal else .018
    bump.inputs['Strength'].default_value=.28
    tree.links.new(noise.outputs[0],bump.inputs['Height'])
    tree.links.new(bump.outputs[0],shader.inputs['Normal'])

def look(sc,plate,materials,rng,index):
    data=_MANIFEST
    envs=list(_ENVS)
    surfaces=list(_SURFACES)
    # Shuffle each block independently so a connector family cannot predict lighting.
    random.Random('env'+str(index//len(envs))).shuffle(envs)
    random.Random('pbr'+str(index//len(surfaces))).shuffle(surfaces)
    env=envs[index%len(envs)]
    surface=surfaces[index%len(surfaces)]
    u=rng.uniform
    world=sc.world
    world.use_nodes=True
    tree=world.node_tree
    tree.nodes.clear()
    bg=tree.nodes.new('ShaderNodeBackground')
    sky=tree.nodes.new('ShaderNodeTexEnvironment')
    sky.image=bpy.data.images.load(str(folder/(env+'_hdri.hdr')),check_existing=True)
    tc=tree.nodes.new('ShaderNodeTexCoord')
    rot=tree.nodes.new('ShaderNodeMapping')
    rot.inputs['Rotation'].default_value[2]=u(-pi,pi)
    tree.links.new(tc.outputs['Generated'],rot.inputs[0])
    tree.links.new(rot.outputs[0],sky.inputs[0])
    tree.links.new(sky.outputs[0],bg.inputs[0])
    bg.inputs[1].default_value=u(.5,1.3)
    tree.links.new(bg.outputs[0],tree.nodes.new('ShaderNodeOutputWorld').inputs[0])
    sc.view_settings.view_transform='AgX'
    sc.view_settings.exposure=u(-.45,.45)
    sc.cycles.max_bounces=7
    sc.cycles.use_adaptive_sampling=True
    sc.cycles.adaptive_threshold=.035
    for ob in sc.objects:
        if ob.type=='LIGHT':
            ob.data.energy*=u(.13,.72)
            ob.data.shape='RECTANGLE'
            ob.data.size_y=u(5,42)
            ob.data.color=rng.choice([(1,.81,.59),(.76,.88,1),(1,.97,.92)])
    tree=plate.node_tree
    bs=tree.nodes.get('Principled BSDF')
    bs.inputs['Metallic'].default_value=.0
    freq=1/u(65,240)
    coord=mapping(tree,(freq,)*3,u(-pi,pi),(rng.random(),rng.random(),0))
    for key in data[surface]:
        im=tree.nodes.new('ShaderNodeTexImage')
        im.image=bpy.data.images.load(str(folder/(surface+'_'+key+'.jpg')),check_existing=True)
        if key!='Diffuse': im.image.colorspace_settings.name='Non-Color'
        tree.links.new(coord,im.inputs[0])
        slot={'Diffuse':'Base Color','Rough':'Roughness','Metal':'Metallic'}.get(key)
        if slot:
            tree.links.new(im.outputs[0],bs.inputs[slot])
        else:
            bump=tree.nodes.new('ShaderNodeBump')
            bump.inputs['Distance'].default_value=u(.08,.28)
            bump.inputs['Strength'].default_value=.42
            tree.links.new(im.outputs[0],bump.inputs['Height'])
            tree.links.new(bump.outputs[0],bs.inputs['Normal'])
    for i,m in enumerate(materials): grain(m,rng,i<2)
    return dict(hdri=env,texture=surface,texture_period_mm=1/freq,exposure=sc.view_settings.exposure)

def novel(rng,kind):
    # Keyed outlines intentionally lack rotational symmetry.
    u=rng.uniform
    n=rng.randint(4,11)
    w,h=u(3.8,9),u(2.3,6)
    phase=u(-.25,.25)
    if kind=='Spline':
        pts=[]
        for i in range(n):
            for j,r in enumerate([.7,1,1,.7]):
                a=phase+2*pi*(i+[.01,.16,.56,.76][j])/n
                if i==0: r*=.66
                pts.append((w*r*cos(a),h*r*sin(a)))
        return [pts]
    if kind=='Polar':
        rs=[u(.52,1.1) for _ in range(n)]
        pts=[]
        for i in range(n*5):
            a=phase+2*pi*i/(5*n)
            t=(1-cos(pi*(i%5)/5))/2
            r=rs[i//5]*(1-t)+rs[(i//5+1)%n]*t
            pts.append((w*r*cos(a),h*r*sin(a)))
        return [pts]
    if kind=='Blade':
        x=u(-w*.6,w*.3)
        y=u(-w*.5,w*.3)
        return [[(-w,-h),(x,-h),(x,-h*.68),(x+w*.35,-h*.68),(x+w*.35,-h),
                 (w*.65,-h),(w,-h*.4),(w,h*.65),(w*.8,h),(y+w*.34,h),
                 (y+w*.34,h*.6),(y,h*.6),(y,h),(-w,h)]]
    pins=[]
    step=u(2.15,3.9)
    for i in range(rng.randint(3,6)):
        for j in [-1,1]:
            if i==0 and j==-1: continue
            r=u(.36,.76)
            sides=rng.choice([4,6,18])
            pins.append([(i*step+r*cos(2*pi*k/sides),j*step*.56+r*sin(2*pi*k/sides)) for k in range(sides)])
    center=max(x for p in pins for x,y in p)/2
    return [[(x-center,y) for x,y in p] for p in pins]

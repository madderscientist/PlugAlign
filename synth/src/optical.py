"""QSFP+ / QSFP28 transceivers and stacked cages. Dimensions in millimetres."""
from math import pi
from connector_spec import Spec

SPECS = {
    'QSFP28': Spec('QSFP28_DenseSwitch', 18.35/2, 12, 100, 'optical_switch', thickness=8.5),
}
TRAVEL = {'QSFP28': 52.4, 'SFP': 49}
PITCH = {'QSFP28': 21, 'SFP': 17}
LC_SPACING = 6.25


def build(kind, plug):
    import generate as g
    import models as m

    if not plug:
        cage(kind)
        return 20.4, 11.2

    # SFF-8661 figs. 5-1/2. Datum Z=0 is the lip of the hood. The
    # 1 mm card sits 5.20 below the top and 1.70 behind the hood.
    steel = g.mat('Brushed stainless', (.57,.59,.61), .91, .29)
    m.box('Overmould',18.35,8.5,6,52.4,steel,r=.44,b=.17)
    hood = m.box('EMI hood',18.35,1.3,0,6,steel,y=3.6,r=.32,b=.14)
    m.cue(hood,'Upper hood',[(x,4.25,z) for x in (-4,0,4) for z in (.36,3.8)])
    for side in (-1,1):
        x=side*8.86
        rail=m.box('Shield guide',.63,7.2,0,6,steel,x,-.65,.24,.1)
        m.cue(rail,'Forward guide',[(side*9.175,y,z) for y in (1.25,2.45) for z in (.32,3.7)])
        lip=m.box('Lower return',1.7,1.1,2,6,steel,side*7.695,-3.7,.26,.11)
        m.cue(lip,'Lower return',[(side*x,-4.25,z) for x in (7.15,8.25) for z in (2.3,3.8,5.5)])
    m.box('FR4 edge card',16.4,1,1.7,6,g.mat('Solder mask',(.008,.13,.054)),y=-.95,b=.12)
    for j in range(19):
        for side in (-1,1):
            start=1.94 if j in (0,3,6,9,12,15,18) else 2.29
            m.box('Hard gold contact',.5,.05,start,5.86,m.brass,(j-9)*.8,-.95+side*.525,.02,.012)
    m.box('Module label',15,.05,18,46,m.coolwhite,y=4.275,r=.02,b=.009)
    for j in range(42):
        m.box('Barcode',(.09,.2,.13,.08,.22)[j%5],.02,32,38,m.black,(j-20.5)*.31,4.31,b=0)
    for j in range(3):
        m.box('ID print',10-j*1.6,.02,24+j*1.65,24.42+j*1.65,m.grey,-1-j*.8,4.31,b=0)
    attached = g.group.get('lc_attached', True)
    tail(kind, g.R, attached)
    return 20.4, 11.2


def tail(kind, rng, attached):
    """Recessed twin LC wells, latched ferrules and an open pull loop."""
    import generate as g
    import models as m
    from mathutils import Matrix

    wide=kind=='QSFP28'
    w=18.35 if wide else 15.4
    seat=TRAVEL[kind]
    end=seat+(14.6 if wide else 10)
    m.box('Latch shoulder',w,8.5,seat,seat+2,m.grey,r=.65,b=.23)
    wells=[g.transform(g.rect(5.46,6.32,.42),s*LC_SPACING/2,-.62) for s in (-1,1)]
    m.prism_with_holes('Duplex LC block',g.rect(w,8.5,.65),wells,seat+2,end,m.steel,.11)
    color=rng.choice([m.green,m.blue,m.black,m.orange,m.red])
    # Extrude in XZ above the boots. The long window runs right through the tab.
    outer=g.transform(g.rect(w,39,2.1),0,end+13.5)
    window=g.transform(g.rect(w-3.35,28,1.9),0,end+11)
    loop=m.ring('Release loop',outer,window,-4.23,-3.05,color,.18)
    loop.data.transform(Matrix.Rotation(pi/2,4,'X'))
    for j in range(4):
        m.box('Thumb ridge',w-3,.22,end+26.4+j*1.54,end+27+j*1.54,color,y=4.34,b=.07)
    for side in (-1,1):
        x=side*LC_SPACING/2
        m.ring('LC alignment sleeve',m.disk(x,-.62,1.64),m.disk(x,-.62,.78),
               seat+2,end-5,m.black,.06)
        if not attached:
            continue
        m.box('LC latch',5.18,5.81,end-5,end+6,m.blue,x,-.62,.52,.16)
        m.make('Optical boot',m.disk(x,-.62,2.45,20),end+6,end+20,m.ivory,.23)
        for j in range(3):
            z=end+20+1.42*j
            m.make('Flex sleeve',m.disk(x,-.62,2.24-.27*j,20),z,z+1.42,m.ivory,.16)
    return end+24.26


def cage(kind):
    import generate as g
    import models as m

    wide=kind=='QSFP28'
    w,h=(20.4,11.2) if wide else (16,11)
    bore=18.9 if wide else 14.1
    seat=TRAVEL[kind]
    m.ring('EMI cage',g.rect(w,h,.42),g.rect(bore,9.2,.32),-seat,-.26,m.steel,.07)
    holes=[g.rect(bore,9.2,.32)]
    for side in (-1,1):
        x=side*(w/2-3.1)
        holes.extend([g.transform(g.rect(3.84,.82,.12),x,5.04),
                      g.transform(g.rect(4.64,.83,.14),x,-5.04)])
    m.prism_with_holes('Stamped rim',g.rect(w,h,.42),holes,-.26,0,m.steel,.022)
    m.box('Cage back',w,h,-seat-1,-seat,m.black,r=.42)
    for side in (-1,1):
        m.box('Card guide',bore-5.7,1.6,-seat,-seat+3,m.grey,y=side*2.08-(.95 if wide else 0),b=.09)
        for j in range(-4,5):
            x=j*(bore-2)/8
            m.box('EMI spring',1.01,.15,-3.8,-.18,m.steel,x,side*4.525,b=.045)
    # One-sided folded latch lands on the face. Either end is sufficient
    # to identify polarity when the leading edge covers the centre.
    for side in (-1,1):
        x=side*(w/2-3.1)
        top=m.box('Spring retainer',3.8,.78,-.26,0,m.brass,x,5.04,.12,.04)
        m.cue(top,'Upper retainer',[(x+dx,y,0) for dx in (-1.68,0,1.68) for y in (4.74,5.34)])
        tab=m.box('Latch land',4.6,.79,-.26,0,m.grey,x,-5.04,.14,.05)
        m.cue(tab,'Lower latch land',[(x+dx,y,0) for dx in (-2,0,2) for y in (-5.34,-4.74)])


def ports(kind):
    return [(j*PITCH[kind],row*12) for j in range(-5,7) for row in (0,1) if j or row]


def switch(kind, style, coal):
    import generate as g
    import models as m
    from mathutils import Matrix

    pitch=PITCH[kind]
    back=-TRAVEL[kind]-1
    width=12*pitch+10
    m.box('Switch chassis',width,45,back-92,back,coal,pitch/2,6,2,.6)
    for x,y in ports(kind):
        start=len(g.group.objects)
        cage(kind)
        transform=Matrix.Translation((x,y,0)) @ Matrix.Rotation(pi if y else 0,4,'Z')
        for ob in list(g.group.objects)[start:]:
            ob.data.transform(transform)
    for sign in (-1,1):
        y=6+sign*17
        outline=g.transform(g.rect(width,10,1),pitch/2,y)
        holes=[m.disk(pitch/2+j*4.2,y+sign*1.9,1.57,16)
               for j in range(-int(width/8.4)+1,int(width/8.4))]
        m.prism_with_holes('Perforated air intake',outline,holes,-5,-1.48,coal,.08)
        m.box('Baffle',width,10,back,-5,m.black,pitch/2,y,b=0)
        strip=y-sign*2.9
        m.box('Port legend',width-2,3.52,-1.48,-1.27,m.blue if style=='plain' else m.grey,
              pitch/2,strip,.4,.06)
        for j in range(12):
            x=(j-5)*pitch
            u=x-sign*3.5
            m.make('Direction triangle',g.transform(g.regular(3,1.42),u,strip,sign*pi/2),
                   -1.27,-1.2,m.white)
            label=str(2*j+(1 if sign>0 else 2))
            for k,char in enumerate(label):
                # Seven-segment ink strokes, flat on the index strip.
                for idx in ('012345','12','01346','01236','1256','02356','023456',
                            '012','0123456','012356')[int(char)]:
                    a,b,c,d=((0,1,1,.18),(.5,.5,.18,1),(.5,-.5,.18,1),(0,-1,1,.18),
                             (-.5,-.5,.18,1),(-.5,.5,.18,1),(0,0,1,.18))[int(idx)]
                    m.box('Port number',c,d,-1.27,-1.2,m.white,x+a+1.54*k,strip+b,b=0)

